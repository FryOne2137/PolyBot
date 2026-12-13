from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from polybot.config import MCTSConfig, ModelConfig, TrainingConfig
from polybot.infrastructure.model_io import load_model, save_model
from polybot.models.policy_value_belief import PolicyValueBeliefNet
from polybot.planning.turn_reply import TurnReplyConfig
from polybot.training import league, mcts_value_stage as stage
from polybot.training.flat_value import EncodedValuePosition, VALUE_PHASES
from polybot.training.run_artifacts import TrainingRun


def _config():
    return ModelConfig(d_model=32, attention_heads=4, transformer_layers=1)


def _settings(tmp_path, *, value_only=False):
    return stage.MCTSValueStage(
        tmp_path / "replay.npz", value_only=value_only,
        collection_games=4, selection_games=4, arena_games=4, minimum_arena_maps=2,
        accepted_search_games=4, leaf_roots=3, leaf_repeats=1, updates=2,
        positions_per_game=3, batch_size=4, replay_capacity=100,
    )


@pytest.mark.parametrize("with_turn_reply", (False, True))
def test_head_only_stage_resumes_replay_and_rejects_regression(tmp_path, monkeypatch, with_turn_reply):
    config = _config()
    candidate, opponent = PolicyValueBeliefNet(config), PolicyValueBeliefNet(config)
    original = deepcopy(candidate.state_dict())
    settings = _settings(tmp_path)
    collected = []
    evaluations = []
    search_collections = []
    evaluation_options = []
    turn_reply = TurnReplyConfig(third_turn_max_actions=12) if with_turn_reply else None

    def collect(model, opponent, training, mcts, games, *, source, excluded_map_seeds, label,
                position_callback=None, **options):
        seeds = list(range(training.seed, training.seed + games // 2))
        assert not set(seeds) & excluded_map_seeds
        rows = [EncodedValuePosition(np.zeros(config.d_model, dtype=np.float32), 1, 1.0, (seed, side), phase)
                for seed in seeds for side in (0, 1) for phase in VALUE_PHASES]
        if position_callback:
            for row in rows:
                position_callback(row, SimpleNamespace(seed=row.game_key[0]), (1, 2))
        if source == "mcts":
            search_collections.append(options)
        else:
            assert "turn_reply" not in options
            assert options.get("turn_starts_only", False) is with_turn_reply
        collected.append((source, label, set(seeds)))
        return rows, {
            "attempted_map_seeds": seeds, "map_seeds": seeds, "terminal_games": games,
            "valid": True, "source": source, "positions": len(rows),
        }

    def probe(_candidate, _opponent, _training, _mcts, positions, **options):
        assert len(positions) == 3 and options["repeats"] == 1
        return [EncodedValuePosition(
            row.features, row.turn, 0.5, (position.seed, 0, index, 1), row.phase
        ) for index, (row, position, _) in enumerate(positions)], {"positions": 3}

    def arena(model, _opponent, _training, _mcts, seeds, **options):
        assert not set(seeds) & options["excluded_map_seeds"]
        evaluations.append(set(seeds))
        evaluation_options.append(options)
        assert any(not torch.equal(p, options["old_head"][key]) for key, p in options["new_head"].items())
        assert stage._frozen_fingerprint(model) == frozen
        return {"accepted": len(evaluations) == 1, "reason": "first_passes" if len(evaluations) == 1 else "regression"}

    monkeypatch.setattr(stage, "collect_value_replay_games", collect)
    monkeypatch.setattr(stage, "collect_mcts_leaf_value_positions", probe)
    monkeypatch.setattr(stage, "evaluate_gameplay_value_stage", arena)
    frozen = stage._frozen_fingerprint(candidate)
    common = dict(
        evaluation_seed=2001, league_evaluation_maps={55}, league_training_maps={56},
        checkpoint_dir=tmp_path, checkpoint_prefix="flat", opponent_value_scale=1.0,
        num_envs=2, num_threads=1, visible_action_history=0, max_pending_leaves=1,
        belief_retries=0, belief_recovery_cycles=1,
    )

    def run(number, reply=turn_reply):
        return stage.run_mcts_value_stage(
            candidate, opponent, config, TrainingConfig(device="cpu", seed=1001), MCTSConfig(),
            settings, run=TrainingRun.create(tmp_path, "runs", str(number)), turn_reply=reply,
            belief_action_mode="root_shield", **common,
        )

    first = run(1)
    assert first["accepted"] and first["sampled_leaf_positions"] > 0
    checkpoint = Path(first["checkpoint"])
    accepted, _ = load_model(checkpoint, torch.device("cpu"))
    assert stage._frozen_fingerprint(accepted) == frozen
    assert any(not torch.equal(state, original[name]) for name, state in accepted.state_dict().items())

    # Simulate another command starting from the original flat checkpoint.
    candidate.load_state_dict(original)
    second = run(2)
    assert not second["accepted"] and second["checkpoint"] == str(checkpoint)
    assert set(first["training_map_seeds"]) < set(second["training_map_seeds"])
    assert not evaluations[0] & evaluations[1]
    assert any(source == "mcts" for source, _, _ in collected[2:])
    for name, state in candidate.state_dict().items():
        torch.testing.assert_close(state, accepted.state_dict()[name], rtol=0, atol=0)
    if turn_reply is None:
        assert "zero_search" not in first["collection"]
        assert "turn_reply" not in search_collections[0]
        assert "turn_reply" not in evaluation_options[0]
    else:
        assert first["collection"]["zero_search"]["terminal_games"] == settings.accepted_search_games
        assert second["collection"]["approved_search"]["terminal_games"] == settings.accepted_search_games
        assert [row["leaf_value_scale"] for row in search_collections] == [0.0, settings.benchmark_scale]
        assert [row["turn_reply_value_scale"] for row in search_collections] == [0.0, 1.0]
        assert all(not row["replace_incomplete"] for row in search_collections)
        for options in (*search_collections, *evaluation_options):
            assert options["turn_reply"] is turn_reply
            assert options["prior_scale"] == 1.0
            assert options["belief_action_mode"] == "root_shield"
            assert options["belief_recovery_cycles"] == 1
        assert first["turn_reply_collection"]["sampling"] == "turn_starts"
        assert first["turn_reply_collection"]["raw_sampling"] == "turn_starts"

        candidate.load_state_dict(original)
        third = run(3, replace(turn_reply, third_turn_max_actions=16))
        assert "zero_search" in third["collection"]
        assert not third["checkpoint"]
        assert third["terminal_replay"]["path"] != first["terminal_replay"]["path"]
        assert set(first["training_map_seeds"]) < set(third["training_map_seeds"])
        assert not evaluations[2] & (evaluations[0] | evaluations[1])


@pytest.mark.parametrize("leaf_count, map_count, selection_reason", [
    (8, 2, "native_leaf_selection"),
    (7, 2, "insufficient_leaf_positions"),
    (8, 1, "insufficient_leaf_maps"),
])
def test_native_leaf_selection_requires_enough_held_out_labels(tmp_path, monkeypatch, leaf_count, map_count, selection_reason):
    config = _config()
    candidate, opponent = PolicyValueBeliefNet(config), PolicyValueBeliefNet(config)
    old_head = deepcopy(candidate.value_head.state_dict())
    settings = replace(_settings(tmp_path), leaf_selection_roots=6)
    seed_groups, probe_options, calls = {}, {}, []

    def collect(model, opponent, training, mcts, games, *, source, excluded_map_seeds, label,
                position_callback=None, **options):
        seeds = list(range(training.seed, training.seed + games // 2))
        group = "selection" if label == "MCTS value selection" else "training"
        seed_groups[group] = set(seeds)
        rows = [EncodedValuePosition(np.zeros(config.d_model, dtype=np.float32), 1, 1.0, (seed, side), phase)
                for seed in seeds for side in (0, 1) for phase in VALUE_PHASES]
        for row in rows:
            position_callback(row, SimpleNamespace(seed=row.game_key[0]), (1, 2))
        return rows, {"attempted_map_seeds": seeds, "map_seeds": seeds, "terminal_games": games,
                      "valid": True, "source": source, "positions": len(rows)}

    def probe(_candidate, _opponent, _training, _mcts, positions, *, label=None, **options):
        group = "selection" if label else "training"
        assert len(positions) == (settings.leaf_selection_roots if label else settings.leaf_roots)
        seeds = sorted({position.seed for _, position, _ in positions})
        assert set(seeds) <= seed_groups[group]
        probe_options[group] = options
        if not label:
            return [], {"positions": 0}
        assert len(seeds) >= map_count
        features = positions[0][0].features
        rows = [EncodedValuePosition(features, 1, 0.5, (seeds[index % map_count], 0, index, 1), "opening")
                for index in range(leaf_count)]
        return rows, {"positions": leaf_count}

    def fit(model, training, rows, validation, settings, *, validation_source, **kwargs):
        calls.append("fit")
        assert validation_source == "mcts_value_native_leaf_holdout"
        assert {row.game_key[0] for row in rows}.isdisjoint(seed_groups["selection"])
        assert {row.game_key[0] for row in validation} == seed_groups["selection"]
        assert len(validation) == leaf_count
        with torch.no_grad():
            next(model.value_head.parameters()).add_(1)
        return {"kept": True, "updates": 1, "reason": "validation_improved"}

    def arena(model, opponent, training, mcts, seeds, **options):
        calls.append("arena")
        assert set(seeds).isdisjoint(seed_groups["training"] | seed_groups["selection"])
        return {"accepted": False, "reason": "gameplay_regression"}

    monkeypatch.setattr(stage, "collect_value_replay_games", collect)
    monkeypatch.setattr(stage, "collect_mcts_leaf_value_positions", probe)
    monkeypatch.setattr(stage, "fit_value_head", fit)
    monkeypatch.setattr(stage, "evaluate_gameplay_value_stage", arena)

    report = stage.run_mcts_value_stage(
        candidate, opponent, config, TrainingConfig(device="cpu", seed=1001), MCTSConfig(), settings,
        evaluation_seed=2001, league_evaluation_maps={55}, league_training_maps={56},
        checkpoint_dir=tmp_path, checkpoint_prefix="flat", opponent_value_scale=1.0, num_envs=2, num_threads=1,
        visible_action_history=0, max_pending_leaves=1, belief_retries=0, belief_recovery_cycles=1,
        run=TrainingRun.create(tmp_path, "runs"),
    )
    assert probe_options["selection"] == probe_options["training"]
    assert seed_groups["training"].isdisjoint(seed_groups["selection"])
    assert seed_groups["selection"].issubset(report["reserved_map_seeds"])
    assert report["leaf_selection"]["reason"] == selection_reason
    passed_selection = selection_reason == "native_leaf_selection"
    assert calls == (["fit", "arena"] if passed_selection else [])
    assert report["reason"] == ("gameplay_regression" if passed_selection else "insufficient_native_leaf_selection")
    assert not report["accepted"] and report["checkpoint"] is None
    for key, state in candidate.value_head.state_dict().items():
        torch.testing.assert_close(state, old_head[key], rtol=0, atol=0)


@pytest.fixture
def value_league(tmp_path, monkeypatch):
    config = _config()
    model = PolicyValueBeliefNet(config)
    champion_path = tmp_path / "champion.pt"
    apprentice_path = tmp_path / "apprentice.pt"
    save_model(champion_path, model, config)
    save_model(apprentice_path, model, config)
    training = TrainingConfig(device="cpu", seed=2137)
    mcts = MCTSConfig(simulations=4, particles=1)
    raw_result = {
        "games": 2.0, "model_a_score": 0.5, "worst_score": 0.5, "model_a_city_captures_per_game": 0.0,
        "completion_rate": 1.0, "valid": True, "score_lower_95": 0.4,
    }
    monkeypatch.setattr(TrainingRun, "_write_plots", lambda self: None)
    monkeypatch.setattr(league, "evaluate_direct_matches", lambda *args, **kwargs: raw_result)
    monkeypatch.setattr(league, "evaluate_direct_population_matches", lambda *args, **kwargs: raw_result)

    def run(*, value_only=False, turn_reply=None):
        if not value_only:
            league._save_belief_apprentice_state(apprentice_path.with_suffix(".pt.json"), {
                "champion_path": str(champion_path.resolve()),
                "champion_fingerprint": league._checkpoint_fingerprint(champion_path),
                "apprentice_fingerprint": league._checkpoint_fingerprint(apprentice_path),
                "validation_signature": league._belief_validation_signature(
                    training, mcts, visible_action_history=0, belief_retries=0,
                    evaluation_seed=league._offset_seed(1001, 17_000_003), evaluation_games=8,
                ),
                "held_out_games": 8, "ready": True, "checked_particles": 1024, "rejection_rate": 0.0,
            })
        return league.train_promotion_league(
            training, training_stage="mcts", champion_mode="mcts", champion_in=champion_path,
            belief_apprentice_path=apprentice_path, checkpoint_dir=tmp_path, checkpoint_prefix="flat",
            rounds=1, promotion_games=4, promotion_score=0.55, promotion_lower_bound=0.50,
            evaluation_seed=1001, evaluation_seed_stride=100, round_seed_stride=100,
            mcts=mcts, num_envs=2, steps=0, updates=0, num_threads=1, max_pending_leaves=1,
            visible_action_history=0, belief_retries=0, belief_calibration_eval_games=8,
            population_size=1, population_games=4, population_max_envs=2, value_bootstrap_games=0,
            mcts_probe_games=4, mcts_gate_games=4, mcts_value_stage=_settings(tmp_path, value_only=value_only),
            mcts_turn_reply=turn_reply, run=TrainingRun.create(tmp_path, "league"),
        )

    return run


@pytest.mark.parametrize("value_only", [False, True])
def test_league_runs_value_before_policy_preflight(value_league, monkeypatch, value_only):
    calls = []

    def train_value(*args, **kwargs):
        calls.append("value")
        return {
            "accepted": False, "checkpoint": None, "active_scale": None, "fit": {"updates": 2},
            "reserved_map_seeds": [81], "training_map_seeds": [80],
            "sampled_leaf_positions": 1, "reason": "no_gameplay_gain",
        }

    def preflight(*args, **kwargs):
        calls.append("preflight")
        return {"valid": False, "games": 0, "model_a_score": 0.0, "invalid_reason": "test gate"}

    def train_policy(*args, **kwargs):
        pytest.fail("the policy learner must not run when value-only is set or preflight fails")

    monkeypatch.setattr(stage, "run_mcts_value_stage", train_value)
    monkeypatch.setattr(league, "evaluate_matches_pool", preflight)
    monkeypatch.setattr(league, "train_population_pool", train_policy)
    result = value_league(value_only=value_only)
    assert calls == (["value"] if value_only else ["value", "preflight"])
    assert result["league_last_mcts_value_updates"] == 2
    assert result["league_last_mcts_started"] == 0


@pytest.mark.parametrize("approved_scale, reply_scale", [(None, 0.0), (0.25, 1.0)])
def test_league_uses_same_turn_reply_in_preflight_and_policy_collection(
    value_league, monkeypatch, approved_scale, reply_scale,
):
    turn_reply = TurnReplyConfig(third_turn_max_actions=12)
    probe_seeds = None
    calls = []

    def assert_search_options(kwargs):
        assert kwargs["turn_reply"] is turn_reply
        assert kwargs["turn_reply_value_scale"] == reply_scale
        assert kwargs["leaf_value_scale"] == (approved_scale or 0.0)

    def train_value(*args, **kwargs):
        calls.append("value")
        assert kwargs["turn_reply"] is turn_reply
        return {
            "accepted": approved_scale is not None, "checkpoint": None, "active_scale": approved_scale,
            "fit": {"updates": 2}, "reserved_map_seeds": [81], "training_map_seeds": [80],
            "sampled_leaf_positions": 1, "reason": "test value decision",
        }

    def evaluate_pool(*args, **kwargs):
        nonlocal probe_seeds
        if "train_policy" in calls:
            assert_search_options(kwargs)
            return {"valid": False, "games": 0, "model_a_score": 0.0, "invalid_reason": "test rung gate"}
        assert not kwargs["model_b_uses_mcts"]
        if kwargs.get("model_a_uses_mcts", True):
            calls.append("search_preflight")
            assert_search_options(kwargs)
            assert 80 in kwargs["excluded_map_seeds"]
            probe_seeds = tuple(args[2].seed + index // 2 for index in range(args[4]))
            return {"valid": True, "games": 4, "model_a_score": 0.75, "evaluated_map_seeds": probe_seeds}
        calls.append("raw_preflight")
        assert not {"turn_reply", "turn_reply_value_scale", "leaf_value_scale"} & kwargs.keys()
        assert kwargs["map_seeds"] == probe_seeds
        return {"valid": True, "games": 4, "model_a_score": 0.50, "evaluated_map_seeds": probe_seeds}

    def train_policy(*args, **kwargs):
        calls.append("train_policy")
        assert_search_options(kwargs)
        assert 81 in kwargs["reserved_seeds"]
        return {"population_pool_games": 4.0, "population_pool_updates": 1.0}

    monkeypatch.setattr(stage, "run_mcts_value_stage", train_value)
    monkeypatch.setattr(league, "evaluate_matches_pool", evaluate_pool)
    monkeypatch.setattr(league, "train_population_pool", train_policy)
    result = value_league(turn_reply=turn_reply)

    assert calls == ["value", "search_preflight", "raw_preflight", "train_policy"]
    assert result["league_last_mcts_value_updates"] == 2
    assert result["league_last_mcts_optimisation_updates"] == 1
