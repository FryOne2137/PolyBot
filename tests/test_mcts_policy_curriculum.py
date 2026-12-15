from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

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


def test_native_policy_arena_uses_only_common_terminal_maps_after_belief_recovery():
    settings = curriculum.MCTSPolicyCurriculum(arena_maps=200, minimum_arena_maps=180)
    maps = tuple(range(1, 201))
    partial = {"valid": False, "partial_evaluation": True}
    old_mcts = _play_scores(maps[10:], (0.0, 1.0))[1]
    arms = {
        "old_raw": _play_scores(maps, (0.0, 1.0)),
        "old_mcts": (partial, old_mcts),
        "new_raw": _play_scores(maps, (0.0, 1.0)),
        "new_mcts": (partial, _play_scores(maps[:10] + maps[20:], (1.0, 1.0))[1]),
    }

    report = curriculum._policy_arena(arms, maps, settings)
    assert report["valid"] and report["passed"]
    assert report["terminal_maps"] == list(maps[20:])
    assert report["planned_maps"] == 200 and report["minimum_terminal_maps"] == 180
    assert report["terminal_maps_per_arm"] == {"old_raw": 200, "old_mcts": 190, "new_raw": 200, "new_mcts": 190}

    arms["new_raw"] = _play_scores(maps, (1.0, 1.0))
    report = curriculum._policy_arena(arms, maps, settings)
    assert report["valid"] and not report["passed"]
    assert report["failed_comparisons"] == ["new_mcts_vs_new_raw"]

    arms["new_raw"] = _play_scores(maps, (0.0, 1.0), truncated=(maps[20],))
    report = curriculum._policy_arena(arms, maps, settings)
    assert not report["valid"] and not report["passed"]
    assert report["terminal_maps"] == list(maps[21:])
    assert report["invalid_reason"] == "insufficient common terminal maps"

    arms["old_mcts"] = ({"valid": False, "invalid_reason": "evaluation aborted"}, old_mcts)
    report = curriculum._policy_arena(arms, maps, settings)
    assert not report["valid"] and not report["terminal_maps"]
    assert report["invalid_reason"] == "old_mcts: evaluation aborted"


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
    preference = replace(target, comparison_index=0, preference=0.0, preference_weight=0.5)
    mixed, maps = curriculum._policy_replay(ledger, "a", [preference], [second[0]], second)
    assert maps == {first[0], second[0]}
    assert mixed[0].comparison_index is None
    assert (mixed[1].comparison_index, mixed[1].preference, mixed[1].preference_weight) == (0, 0.0, 0.5)


@pytest.mark.parametrize("candidate_wins", [False, True])
@pytest.mark.parametrize("three_turn", [False, True])
def test_native_policy_saves_only_after_held_out_admission(monkeypatch, tmp_path, candidate_wins, three_turn):
    candidate = torch.nn.Module()
    candidate.shared_action_policy = torch.nn.Linear(4, 1)
    candidate.value_head = torch.nn.Linear(4, 1)
    candidate.belief_heads = torch.nn.Linear(4, 1)
    candidate.config = None
    original = deepcopy(candidate.state_dict())
    next_head = {name: torch.full_like(weight, 5) for name, weight in candidate.shared_action_policy.state_dict().items()}
    next_joint_heads = {name: torch.full_like(weight, 5) for name, weight in original.items()}
    collected = set()
    pool_options = {}
    mcts = MCTSConfig()
    if three_turn:
        from polybot.evaluation.verified_turn_reply import VerifiedTurnReplyConfig

        pool_options["verified_turn_reply"] = VerifiedTurnReplyConfig()
        mcts = MCTSConfig(simulations=64, particles=2)

    def collect(*args, **kwargs):
        assert kwargs["pool_options"] == pool_options
        maps = args[4]
        collected.update(maps)
        if three_turn:
            kwargs["auxiliary_out"].extend(
                SimpleNamespace(value_loss_weight=1, hidden_mask=np.ones(1, dtype=bool), map_seed=seed) for seed in maps
            )
        examples = [TurnPlanPolicyTarget(torch.ones(2, 4), torch.tensor([0.2, 0.8]), 0)] * len(maps)
        return examples, {"valid": True, "target_map_seeds": list(maps)}

    def play(*args, model_a_uses_mcts, **kwargs):
        maps = args[4]
        assert collected.isdisjoint(maps)
        assert kwargs["skip_failed_fixed_pairs"] == model_a_uses_mcts
        if model_a_uses_mcts and three_turn:
            assert kwargs["verified_turn_reply"] is pool_options["verified_turn_reply"]
        else:
            assert "verified_turn_reply" not in kwargs
        fitted = bool((candidate.shared_action_policy.weight == 5).all())
        wins = fitted and model_a_uses_mcts and candidate_wins
        return _play_scores(maps, (float(wins), 1.0))

    def save(path, model, config):
        assert bool((model.shared_action_policy.weight == 5).all())
        assert bool((model.value_head.weight == 5).all()) == three_turn
        assert bool((model.belief_heads.weight == 5).all()) == three_turn
        path.touch()

    def fit_joint(model, policy, auxiliary, training, **kwargs):
        assert three_turn and len(auxiliary) == len(policy) == 2
        return next_joint_heads, {"updates": 1, "policy_updates": 1, "value_updates": 1, "belief_updates": 1}

    monkeypatch.setattr(curriculum, "collect_mcts_policy_pairs", collect)
    monkeypatch.setattr(curriculum, "fit_turn_plan_policy", lambda *args, **kwargs: (next_head, {}))
    monkeypatch.setattr(curriculum, "fit_joint_mcts_heads", fit_joint)
    monkeypatch.setattr(curriculum, "joint_aux_replay", lambda _path, _identity, rows, _maps: rows)
    monkeypatch.setattr(curriculum, "run_paired_pool_arm", play)
    monkeypatch.setattr(curriculum, "save_model", save)
    path = tmp_path / "proposed.pt"
    report = curriculum.run_mcts_policy_round(
        candidate, torch.nn.Module(), TrainingConfig(seed=101), mcts,
        curriculum.MCTSPolicyCurriculum(collection_maps=2, minimum_positive_positions=2),
        evaluation_seed=101, seed_ledger=tmp_path / "maps.sqlite", run_directory=tmp_path,
        replay_directory=tmp_path, replay_identity={}, pool_options=pool_options, checkpoint_path=path,
    )
    assert report["mode"] == ("three_turn" if three_turn else "native_mcts")
    assert report["training_heads"] == (["policy", "value", "belief"] if three_turn else ["policy"])
    assert report["policy_accepted"] == path.exists() == candidate_wins
    if not candidate_wins:
        for name, weight in candidate.state_dict().items():
            assert torch.equal(weight, original[name])


def test_replay_only_keeps_proposal_for_a_fresh_arena(monkeypatch, tmp_path):
    candidate = torch.nn.Module()
    candidate.encoder = torch.nn.Linear(4, 4)
    candidate.shared_action_policy = torch.nn.Linear(4, 1)
    candidate.config = None
    proposal = deepcopy(candidate)
    with torch.no_grad():
        proposal.shared_action_policy.weight.fill_(5)
    training = TrainingConfig(seed=101, max_moves=1600)
    settings = curriculum.MCTSPolicyCurriculum(
        collection_maps=2, arena_maps=2, minimum_arena_maps=2, minimum_positive_positions=2,
    )
    ledger = tmp_path / "maps.sqlite"
    train_maps, previous_arena = curriculum._reserve_maps(ledger, 101, 101, settings)
    identity = curriculum._fingerprint({"candidate": curriculum.model_fingerprint(candidate)})
    target = TurnPlanPolicyTarget(torch.ones(2, 4), torch.tensor([0.3, 0.7]), 1)
    curriculum._policy_replay(ledger, identity, [target, target], train_maps, train_maps)
    proposal_path = tmp_path / "proposal.pt"
    checkpoint_path = tmp_path / "accepted.pt"
    fitted = []
    seen = []

    def collect(*args, **kwargs):
        pytest.fail("replay-only mode collected new pairs")

    def fit(model, replay, **options):
        fitted.append(len(replay))
        return proposal.shared_action_policy.state_dict(), {"updates": 1}

    def save(path, model, config):
        assert path == proposal_path
        torch.testing.assert_close(model.shared_action_policy.weight, proposal.shared_action_policy.weight)
        path.touch()

    def play(*args, model_a_uses_mcts, model_a_label, **kwargs):
        assert args[2].max_moves == 2400
        assert proposal_path.is_file()
        has_proposal = torch.equal(candidate.shared_action_policy.weight, proposal.shared_action_policy.weight)
        assert has_proposal == model_a_label.startswith("fitted")
        maps = args[4]
        assert set(maps).isdisjoint(train_maps + previous_arena)
        seen.append(maps)
        return _play_scores(maps, (0.0, 1.0))

    monkeypatch.setattr(curriculum, "collect_mcts_policy_pairs", collect)
    monkeypatch.setattr(curriculum, "fit_turn_plan_policy", fit)
    monkeypatch.setattr(curriculum, "run_paired_pool_arm", play)
    monkeypatch.setattr(curriculum, "save_model", save)
    options = dict(
        evaluation_seed=101, seed_ledger=ledger, run_directory=tmp_path, replay_directory=tmp_path,
        replay_identity={}, pool_options={}, checkpoint_path=checkpoint_path,
    )
    replay_only = replace(settings, replay_only=True, arena_max_moves=2400)
    original = deepcopy(candidate.state_dict())
    report = curriculum.run_mcts_policy_round(
        candidate, torch.nn.Module(), training, MCTSConfig(), replay_only, **options,
    )
    assert fitted == [2]
    assert report["replay_targets"] == 2 and report["collection_maps"] == []
    assert report["proposal_checkpoint"] == str(proposal_path)
    assert not report["policy_accepted"] and not checkpoint_path.exists()
    assert len(seen) == 4 and len(set(seen)) == 1
    for name, weight in candidate.state_dict().items():
        torch.testing.assert_close(weight, original[name])

    retest = curriculum.run_mcts_policy_round(
        candidate, torch.nn.Module(), training, MCTSConfig(), replay_only, proposal=proposal, **options,
    )
    assert fitted == [2]
    assert len(seen) == 8 and len(set(seen[4:])) == 1
    assert set(report["arena_maps"]).isdisjoint(retest["arena_maps"])
    assert retest["reason"] == report["reason"]
