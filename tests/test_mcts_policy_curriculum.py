from copy import deepcopy

import numpy as np
import pytest
import torch

from polybot.config import MCTSConfig, TrainingConfig
from polybot.training import mcts_policy_curriculum as curriculum
from polybot.training.turn_plan_policy import TurnPlanPolicyTarget


def _play_scores(maps, seat_scores, *, truncated=()):
    return {"valid": True}, [
        {"map_seed": seed, "model_a_player": seat, "score_a": seat_scores[seat], "truncated": int(seed in truncated)}
        for seed in maps for seat in (0, 1)
    ]


def test_native_policy_arena_requires_measured_search_gain_on_common_terminal_maps():
    settings = curriculum.MCTSPolicyCurriculum()
    maps = tuple(range(1, 17))
    arms = dict.fromkeys(("old_raw", "old_mcts", "new_raw"), _play_scores(maps, (0.0, 1.0)))
    arms["new_mcts"] = _play_scores(maps, (1.0, 1.0))
    assert curriculum._policy_arena(arms, maps, settings)["passed"]

    arms["new_raw"] = arms["new_mcts"]
    report = curriculum._policy_arena(arms, maps, settings)
    assert report["valid"] and not report["passed"]
    assert not report["comparisons"]["new_mcts_vs_new_raw"]["passed"]

    arms["new_raw"] = _play_scores(maps, (0.0, 1.0), truncated=maps[:2])
    report = curriculum._policy_arena(arms, maps, settings)
    assert not report["passed"] and not report["valid"]
    assert report["terminal_maps"] == list(maps[2:])


def test_native_policy_replay_and_arena_never_reuse_the_same_map(tmp_path):
    settings = curriculum.MCTSPolicyCurriculum(collection_maps=2)
    ledger = tmp_path / "maps.sqlite"
    first, first_arena = curriculum._reserve_maps(ledger, 101, 101, settings)
    second, second_arena = curriculum._reserve_maps(ledger, 101, 101, settings)
    assert len(set(first + first_arena + second + second_arena)) == 36

    target = TurnPlanPolicyTarget(torch.ones(2, 4), torch.tensor([0.3, 0.7]), 1)
    cached, maps = curriculum._policy_replay(ledger, "a", [target], [first[0]], first)
    assert maps == {first[0]}
    np.testing.assert_array_equal(cached[0].actions, target.actions)
    assert cached[0].index == target.index
    with pytest.raises(ValueError, match="collection maps"):
        curriculum._policy_replay(ledger, "a", [target], [first_arena[0]], second)
    assert curriculum._policy_replay(ledger, "b", [], [], second) == ([], set())
    assert curriculum._policy_replay(ledger, "a", [], [], second)[1] == {first[0]}


@pytest.mark.parametrize("candidate_wins", [False, True])
def test_native_policy_saves_only_after_held_out_admission(monkeypatch, tmp_path, candidate_wins):
    candidate = torch.nn.Module()
    candidate.shared_action_policy = torch.nn.Linear(4, 1)
    candidate.config = None
    original = deepcopy(candidate.state_dict())
    next_head = {name: torch.full_like(weight, 5) for name, weight in candidate.shared_action_policy.state_dict().items()}
    collected = set()

    def collect(*args, **kwargs):
        maps = args[4]
        collected.update(maps)
        examples = [TurnPlanPolicyTarget(torch.ones(2, 4), torch.tensor([0.2, 0.8]), 0)] * len(maps)
        return examples, {"valid": True, "target_map_seeds": list(maps)}

    def play(*args, model_a_uses_mcts, **kwargs):
        maps = args[4]
        assert collected.isdisjoint(maps)
        fitted = bool((candidate.shared_action_policy.weight == 5).all())
        wins = fitted and model_a_uses_mcts and candidate_wins
        return _play_scores(maps, (float(wins), 1.0))

    def save(path, model, config):
        assert bool((model.shared_action_policy.weight == 5).all())
        path.touch()

    monkeypatch.setattr(curriculum, "collect_mcts_policy_pairs", collect)
    monkeypatch.setattr(curriculum, "fit_turn_plan_policy", lambda *args, **kwargs: (next_head, {}))
    monkeypatch.setattr(curriculum, "run_paired_pool_arm", play)
    monkeypatch.setattr(curriculum, "save_model", save)
    path = tmp_path / "proposed.pt"
    report = curriculum.run_mcts_policy_round(
        candidate, torch.nn.Module(), TrainingConfig(seed=101), MCTSConfig(),
        curriculum.MCTSPolicyCurriculum(collection_maps=2, minimum_positive_positions=2),
        evaluation_seed=101, seed_ledger=tmp_path / "maps.sqlite", run_directory=tmp_path,
        replay_directory=tmp_path, replay_identity={}, pool_options={}, checkpoint_path=path,
    )
    assert report["policy_accepted"] == path.exists() == candidate_wins
    if not candidate_wins:
        for name, weight in candidate.state_dict().items():
            assert torch.equal(weight, original[name])
