from copy import deepcopy
from dataclasses import replace
import json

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
