from copy import deepcopy
from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from polybot.config import MCTSConfig, ModelConfig, TrainingConfig
from polybot.planning.turn_plan import TurnPlanConfig
from polybot.training import turn_plan_curriculum as curriculum
from polybot.training.flat_experiments import FlatImprovements
from polybot.training.flat_value import EncodedValuePosition
from polybot.training.run_artifacts import TrainingRun
from polybot.training.turn_plan_policy import TurnPlanPolicyTarget, fit_turn_plan_policy


class _Candidate(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = ModelConfig(d_model=4)
        self.value_head = torch.nn.Linear(4, 1, bias=False)
        self.shared_action_policy = torch.nn.Linear(4, 1)


def _game_rows(maps, wins):
    return {"valid": True}, [
        {"map_seed": seed, "model_a_player": seat, "score_a": float(wins or seat == 1), "truncated": 0}
        for seed in maps for seat in (0, 1)
    ]


def test_collection_reservoir_caps_new_pairs_per_game(monkeypatch):
    settings = curriculum.TurnPlanCurriculum(pairs_per_game=3)
    maps = (2137, 2138)

    def play(*args, plan_pair_callback, **kwargs):
        for seed in maps:
            for seat in (0, 1):
                for move in range(100):
                    plan_pair_callback({"map_seed": seed, "seat": seat, "moves": move}, move)
        return {"valid": True}, []

    def label(candidate, opponent, captures, *args, **kwargs):
        assert len(captures) == 2 * len(maps) * settings.pairs_per_game
        for seed in maps:
            for seat in (0, 1):
                moves = {pair for context, pair in captures
                         if (context["map_seed"], context["seat"]) == (seed, seat)}
                assert len(moves) == settings.pairs_per_game
                assert max(moves) >= settings.pairs_per_game
        return [], {"captured_pairs": len(captures)}

    monkeypatch.setattr(curriculum, "_play", play)
    monkeypatch.setattr(curriculum, "label_turn_plan_pairs", label)
    _, report = curriculum._collect_pairs(
        None, None, TrainingConfig(), MCTSConfig(), TurnPlanConfig(), maps, settings,
        {"visible_action_history": 32, "max_envs": 4}, "test collection",
    )
    assert report["labels"]["captured_pairs"] == 12


def test_replay_update_keeps_historical_pairs_above_the_new_per_game_limit(tmp_path):
    database_path = tmp_path / "maps.sqlite"
    replay_path = tmp_path / "pairs.npz"
    identity = {"feature_width": 4}

    def rows(seed, count):
        return [EncodedValuePosition(np.zeros(4, dtype=np.float32), 0, target, (seed, 0, 0, move), "opening")
                for move in range(count) for target in (-1.0, 1.0)]

    historical_maps = range(2000, 2048)
    historical = [row for index, seed in enumerate(historical_maps) for row in rows(seed, 4 if index < 18 else 3)]
    fresh = rows(2138, 3)
    curriculum.save_turn_plan_replay(replay_path, historical, identity=identity, attempted_map_seeds=historical_maps)
    replay = curriculum._update_replay(database_path, replay_path, identity, fresh, (2138,), (2139,), 4096)
    assert [(row.game_key, row.return_target) for row in replay] == [
        (row.game_key, row.return_target) for row in historical + fresh
    ]


def test_followup_collection_shares_the_pair_limit_with_post_reply_labels(monkeypatch):
    settings = curriculum.TurnPlanCurriculum(pairs_per_game=3)
    maps = (2137, 2138)
    by_horizon = {}

    def play(*args, plan_pair_callback, **kwargs):
        for seed in maps:
            for seat in (0, 1):
                for move in range(10):
                    plan_pair_callback({"map_seed": seed, "seat": seat, "moves": move}, SimpleNamespace(followup=move))
        return {"valid": True}, []

    def label(candidate, opponent, captures, *args, horizon=2, **kwargs):
        by_horizon[horizon] = [(context["map_seed"], context["seat"]) for context, _ in captures]
        return [], {"captured_pairs": len(captures)}

    monkeypatch.setattr(curriculum, "_play", play)
    monkeypatch.setattr(curriculum, "label_turn_plan_pairs", label)
    _, report = curriculum._collect_pairs(
        None, None, TrainingConfig(), MCTSConfig(), TurnPlanConfig(third_turn_max_actions=16), maps, settings,
        {"visible_action_history": 32, "max_envs": 4}, "test collection",
    )
    for seed in maps:
        for seat in (0, 1):
            assert by_horizon[2].count((seed, seat)) == 1
            assert by_horizon[3].count((seed, seat)) == 2
    assert report["followup_labels"]["captured_pairs"] == 8


def test_followup_training_reuses_previous_replay_and_tests_native_transfer_on_fresh_maps(monkeypatch, tmp_path):
    candidate, opponent = _Candidate(), _Candidate()
    settings = curriculum.TurnPlanCurriculum(collection_maps=2, selection_maps=2, arena_maps=8, minimum_arena_maps=8,
                                             native_transfer_maps=8)
    shallow, deep = TurnPlanConfig(), TurnPlanConfig(third_turn_max_actions=16)
    original = deepcopy(candidate.value_head.state_dict())
    proposed = {"weight": torch.full_like(original["weight"], 2.0)}
    native_maps = []

    def collect(*args):
        plan, maps = args[4:6]
        signs = (1, -1) if plan.third_turn_max_actions else (1,)
        return [EncodedValuePosition(np.zeros(4, dtype=np.float32), 0, target, (seed, 0, 0, 0), "opening", sign)
                for seed in maps for sign in signs for target in (-1.0, 1.0)], {}

    def fit(model, replay, selection, followup_replay, followup_selection, *args, **kwargs):
        assert len(replay) == len(selection) == 8
        assert len(followup_replay) == len(followup_selection) == 4
        assert all(row.to_root_sign == -1 for row in followup_replay + followup_selection)
        assert {row.game_key[0] for row in replay + followup_replay}.isdisjoint(
            row.game_key[0] for row in selection + followup_selection
        )
        return proposed, {"reason": "selection_improved"}

    def play(model, opponent, training, mcts, maps, options, label, *, plan=None):
        if label != "raw control":
            assert plan.third_turn_max_actions == 16
        return _game_rows(maps, label == "fitted turn plans")

    def transfer(model, opponent, training, mcts, maps, **kwargs):
        assert mcts.simulations == 32 and mcts.particles == 4
        assert kwargs["leaf_value_scale"] == kwargs["opponent_value_scale"] == deep.value_scale
        assert torch.equal(kwargs["old_head"]["weight"], original["weight"])
        assert torch.equal(kwargs["new_head"]["weight"], proposed["weight"])
        native_maps.extend(maps)
        return {"accepted": False, "reason": "new_value_not_better_than_both"}

    monkeypatch.setattr(curriculum, "_collect_pairs", collect)
    monkeypatch.setattr(curriculum, "fit_turn_plan_value", lambda *args, **kwargs: (None, {}))
    monkeypatch.setattr(curriculum, "fit_turn_plan_followup_value", fit)
    monkeypatch.setattr(curriculum, "_play", play)
    monkeypatch.setattr(curriculum, "evaluate_gameplay_value_stage", transfer)
    options = dict(evaluation_seed=7253, replay_directory=tmp_path / "replay", checkpoint_dir=tmp_path / "models",
                   checkpoint_prefix="test", pool_options={"visible_action_history": 32, "belief_retries": 4, "max_envs": 4})
    old = curriculum.run_turn_plan_round(candidate, opponent, TrainingConfig(), MCTSConfig(), shallow, settings,
                                         FlatImprovements(), run=TrainingRun(tmp_path / "old"), **options)
    new = curriculum.run_turn_plan_round(candidate, opponent, TrainingConfig(), MCTSConfig(), deep, settings,
                                         FlatImprovements(), run=TrainingRun(tmp_path / "new"), **options)
    assert old["replay_path"] == new["replay_path"] != new["followup_replay_path"]
    assert new["replay_pairs"] == 4 and new["followup_replay_pairs"] == 2
    assert new["value_accepted"] and new["value_checkpoint"].is_file()
    assert not new["native_value_transfer"]["accepted"]
    assert native_maps == list(new["maps"]["native_transfer"])
    assert set(native_maps).isdisjoint(seed for name, maps in new["maps"].items() if name != "native_transfer" for seed in maps)
    assert torch.equal(candidate.value_head.weight, proposed["weight"])


@pytest.mark.parametrize("improves_gameplay", [False, True])
def test_round_retains_value_only_after_fresh_gameplay_gate(monkeypatch, tmp_path, improves_gameplay):
    candidate, opponent = _Candidate(), _Candidate()
    original = deepcopy(candidate.value_head.state_dict())
    proposed = {"weight": torch.full_like(original["weight"], 2.0)}
    settings = curriculum.TurnPlanCurriculum(collection_maps=2, selection_maps=2, arena_maps=8, minimum_arena_maps=8)
    captures = {}

    def collect(*args):
        maps, label = args[5], args[8]
        captures[label] = maps
        return [EncodedValuePosition(np.zeros(4, dtype=np.float32), 0, target, (seed, 0, 0, 0), "opening")
                for seed in maps for target in (-1.0, 1.0)], {}

    def fit(model, replay, selection, *args, **kwargs):
        assert {row.game_key[0] for row in replay}.isdisjoint(row.game_key[0] for row in selection)
        return proposed, {"reason": "selection_improved"}

    arena_maps = []

    def play(model, opponent, training, mcts, maps, options, label, **kwargs):
        arena_maps.append(maps)
        if label == "fitted turn plans":
            assert torch.equal(model.value_head.weight, proposed["weight"])
        return _game_rows(maps, improves_gameplay and label == "fitted turn plans")

    monkeypatch.setattr(curriculum, "_collect_pairs", collect)
    monkeypatch.setattr(curriculum, "fit_turn_plan_value", fit)
    monkeypatch.setattr(curriculum, "_play", play)
    pool = {"visible_action_history": 32, "belief_retries": 4, "max_envs": 4}
    report = curriculum.run_turn_plan_round(
        candidate, opponent, TrainingConfig(), MCTSConfig(), TurnPlanConfig(), settings, FlatImprovements(),
        evaluation_seed=7253, replay_directory=tmp_path / "replay", checkpoint_dir=tmp_path / "models",
        checkpoint_prefix="test", pool_options=pool, run=TrainingRun(tmp_path / "logs"),
    )

    assert arena_maps and all(maps == arena_maps[0] for maps in arena_maps)
    assert set(arena_maps[0]).isdisjoint(seed for maps in captures.values() for seed in maps)
    assert report["replay_pairs"] == 2
    with np.load(report["replay_path"], allow_pickle=False) as archive:
        planner_identity = json.loads(archive["metadata"].item())["identity"]["planner"]
    assert set(planner_identity) == {
        "candidates", "max_actions", "confirm_particles", "min_gain", "temperature",
        "turn_interval", "value_scale", "tactical_only",
    }
    assert report["value_accepted"] is improves_gameplay
    assert report["policy_accepted"] is False
    assert torch.equal(candidate.value_head.weight, (proposed if improves_gameplay else original)["weight"])
    if improves_gameplay:
        assert report["value_checkpoint"].is_file()
    else:
        assert report["value_checkpoint"] is None
        assert not list((tmp_path / "models").glob("*.pt"))


def test_map_reservations_survive_restart_and_policy_stage(tmp_path):
    config = curriculum.TurnPlanCurriculum(collection_maps=2, selection_maps=2, arena_maps=8, minimum_arena_maps=8)
    path = tmp_path / "maps.sqlite"
    first, reserved, _ = curriculum._allocate_schedules(path, 500, 500, config)
    again, all_reserved, outside_selection = curriculum._allocate_schedules(path, 500, 500, replace(config, policy_updates=4))
    assert set(reserved) <= set(all_reserved)
    assert set(again["policy_arena"]) <= set(all_reserved)
    assert set(first["selection"]).isdisjoint(outside_selection)
    assert set(first["train"]) <= set(outside_selection)
    scheduled = [seed for stage in (first, again) for maps in stage.values() for seed in maps]
    assert len(set(scheduled)) == len(scheduled)


def test_distillation_updates_a_candidate_scorer_and_preserves_incumbent():
    model = _Candidate()
    original = deepcopy(model.state_dict())
    actions = torch.tensor([[1.0, 0, 0, 0], [-1.0, 0, 0, 0]])
    probabilities = model.shared_action_policy(actions).detach().squeeze(-1).softmax(dim=-1)
    example = TurnPlanPolicyTarget(actions, probabilities, 0)
    head, report = fit_turn_plan_policy(model, [example], updates=4, batch_size=2, learning_rate=0.01, seed=3)
    assert report["updates"] == 4
    assert not torch.equal(head["weight"], original["shared_action_policy.weight"])
    assert all(torch.equal(value, original[key]) for key, value in model.state_dict().items())
