from copy import deepcopy
from dataclasses import replace
import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from polybot.config import MCTSConfig, TrainingConfig
from polybot.evaluation.verified_turn_reply import VerifiedTurnReplyConfig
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


def test_candidate_screen_preserves_why_incumbent_hypotheses_failed():
    maps = (11, 12, 13, 14)
    _, completed = _play_scores(maps[2:], (0.0, 1.0))
    failures = [{"map_seeds": [11, 11], "diagnostics": [{"reason": "legal_action_mismatch"}]}]
    outcome = {
        "valid": False, "partial_evaluation": True, "evaluation_skipped_pair_events": failures,
        "three_turn_checked_belief_roots": 40, "three_turn_two_distinct_belief_roots": 30,
    }

    def play(label, search, schedule):
        assert label == "confirm incumbent" and search and schedule == maps
        return outcome, completed

    report = {}
    ranked = curriculum._screen_policy_variants(
        [], None, None, play, maps, report, phase="confirm",
    )
    assert not ranked and report["reason"] == "insufficient_incumbent_screen_maps"
    assert report["incumbent_belief"] == {
        "checked_roots": 40, "two_distinct_roots": 30, "two_distinct_fraction": 0.75,
        "skipped_pair_events": failures,
    }


def test_native_policy_replay_and_arena_never_reuse_the_same_map(tmp_path):
    settings = curriculum.MCTSPolicyCurriculum(collection_maps=2)
    ledger = tmp_path / "maps.sqlite"
    first, first_screen, first_confirmation, first_arena = curriculum._reserve_maps(
        ledger, 101, 101, settings, screen_candidates=True,
    )
    second, second_screen, second_confirmation, second_arena = curriculum._reserve_maps(
        ledger, 101, 101, settings, screen_candidates=True,
    )
    assert first_confirmation == second_confirmation == ()
    all_maps = first + first_screen + first_arena + second + second_screen + second_arena
    assert len(set(all_maps)) == len(all_maps) == 52

    target = TurnPlanPolicyTarget(torch.ones(2, 4), torch.tensor([0.3, 0.7]), 1)
    cached, maps = curriculum._policy_replay(ledger, "a", [target], [first[0]], first)
    assert maps == {first[0]}
    np.testing.assert_array_equal(cached[0].actions, target.actions)
    assert cached[0].index == target.index
    with pytest.raises(ValueError, match="collection maps"):
        curriculum._policy_replay(ledger, "a", [target], [first_arena[0]], second)
    with pytest.raises(ValueError, match="collection maps"):
        curriculum._policy_replay(ledger, "a", [target], [first_screen[0]], second)
    assert curriculum._policy_replay(ledger, "b", [], [], second) == ([], set())
    assert curriculum._policy_replay(ledger, "a", [], [], second)[1] == {first[0]}
    preference = replace(target, comparison_index=0, preference=0.0, preference_weight=0.5)
    mixed, maps = curriculum._policy_replay(ledger, "a", [preference], [second[0]], second)
    assert maps == {first[0], second[0]}
    assert mixed[0].comparison_index is None
    assert (mixed[1].comparison_index, mixed[1].preference, mixed[1].preference_weight) == (0, 0.0, 0.5)


@pytest.mark.parametrize("candidate_wins", [False, True])
@pytest.mark.parametrize("three_turn", [False, True])
def test_native_policy_saves_proposal_before_held_out_admission(monkeypatch, tmp_path, candidate_wins, three_turn):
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
        assert (tmp_path / "proposal.pt").is_file()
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
    assert report["proposal_checkpoint"] == str(tmp_path / "proposal.pt")
    assert report["policy_accepted"] == path.exists() == candidate_wins
    if not candidate_wins:
        for name, weight in candidate.state_dict().items():
            assert torch.equal(weight, original[name])


@pytest.mark.parametrize("valid_screen, screen_only", [(True, False), (False, False), (True, True)])
def test_joint_mcts_screens_two_fits_before_promotion(monkeypatch, tmp_path, valid_screen, screen_only):
    candidate = torch.nn.Module()
    candidate.config = None
    heads = ("shared_action_policy", "value_head", "belief_heads")
    for head in heads:
        candidate.add_module(head, torch.nn.Linear(4, 1))
    with torch.no_grad():
        for weight in candidate.parameters():
            weight.zero_()

    original = curriculum.joint_mcts_head_state(candidate)
    fits = []
    train_maps = ()
    screens, confirmations, arena, saves = [], [], [], []
    proposal_path = tmp_path / "proposal.pt"
    checkpoint_path = tmp_path / "accepted.pt"
    seed_ledger = tmp_path / "maps.sqlite"

    def collect(model, opponent, training, mcts, maps, *, auxiliary_out, **kwargs):
        nonlocal train_maps
        train_maps = maps
        target = TurnPlanPolicyTarget(torch.ones(2, 4), torch.tensor([0.3, 0.7]), 1)
        auxiliary_out.extend(SimpleNamespace(value_loss_weight=1, hidden_mask=np.ones(1, dtype=bool)) for _ in maps)
        return [target] * len(maps), {"valid": True, "target_map_seeds": list(maps)}

    def fit(model, policy, auxiliary, training, *, seed, learning_rate, **kwargs):
        for name, weight in model.state_dict().items():
            torch.testing.assert_close(weight, original[name])
        assert len(policy) == len(auxiliary) == 2
        fits.append((seed, learning_rate))
        return {name: torch.full_like(weight, len(fits)) for name, weight in original.items()}, {
            "updates": 1, "policy_updates": 1, "value_updates": 1, "belief_updates": 1,
        }

    def play(model, opponent, training, mcts, maps, *, model_a_label, model_a_uses_mcts, **kwargs):
        assert set(maps).isdisjoint(train_maps)
        markers = tuple(getattr(model, head).weight[0, 0].item() for head in heads)
        if screen_only and screens and maps != screens[0][1]:
            assert model_a_uses_mcts and not proposal_path.exists()
            confirmations.append((maps, markers))
            return _play_scores(maps, (float(markers == (2, 0, 0)), 1.0))
        if model_a_label.startswith("screen "):
            screens.append((model_a_label, maps, markers))
            assert model_a_uses_mcts and not proposal_path.exists()
            best = markers == (0, 2, 0)
            truncated = maps[:1] if best else ()
            if not valid_screen and model_a_label != "screen incumbent":
                truncated = maps[:2]
            score = 0.5 if screen_only and markers == (2, 0, 0) else float(best)
            return _play_scores(maps, (score, 1.0), truncated=truncated)
        arena.append((model_a_label, maps, markers))
        assert proposal_path.is_file()
        wins = model_a_uses_mcts and model_a_label == "fitted MCTS"
        return _play_scores(maps, (float(wins), 1.0))

    def save(path, model, config):
        selected_head = "shared_action_policy." if screen_only else "value_head."
        for name, weight in model.state_dict().items():
            expected = torch.full_like(weight, 2) if name.startswith(selected_head) else original[name]
            torch.testing.assert_close(weight, expected)
        saves.append(path)
        path.touch()

    monkeypatch.setattr(curriculum, "collect_mcts_policy_pairs", collect)
    monkeypatch.setattr(curriculum, "joint_aux_replay", lambda _path, _identity, rows, _maps: rows)
    monkeypatch.setattr(curriculum, "fit_joint_mcts_heads", fit)
    monkeypatch.setattr(curriculum, "run_paired_pool_arm", play)
    monkeypatch.setattr(curriculum, "save_model", save)
    report = curriculum.run_mcts_policy_round(
        candidate, torch.nn.Module(), TrainingConfig(seed=101), MCTSConfig(simulations=64, particles=2),
        curriculum.MCTSPolicyCurriculum(
            collection_maps=2, arena_maps=6, minimum_arena_maps=6, minimum_positive_positions=2,
            policy_fit_attempts=2, candidate_screen_maps=4,
            screen_only=screen_only, candidate_screen_finalists=2,
            candidate_confirmation_maps=4 if screen_only else 0,
        ),
        evaluation_seed=101, seed_ledger=seed_ledger, run_directory=tmp_path,
        replay_directory=tmp_path, replay_identity={}, pool_options={"verified_turn_reply": VerifiedTurnReplyConfig()},
        checkpoint_path=checkpoint_path,
    )
    screen_maps = screens[0][1]
    assert fits == [(train_maps[0], 0.0001), (train_maps[0] + 1, 0.00005)]
    assert len(screens) == 9 and all(maps == screen_maps for _, maps, _ in screens)
    assert screens[0] == ("screen incumbent", screen_maps, (0, 0, 0))
    selection = report["candidate_selection"]
    assert len(selection["variants"]) == 8
    assert selection["map_seeds"] == list(screen_maps)
    if not valid_screen:
        assert not arena and not saves
        assert report["reason"] == "no_fit_with_enough_screen_maps"
        assert selection["selected_variant"] is None and not report["policy_accepted"]
        for name, weight in candidate.state_dict().items():
            torch.testing.assert_close(weight, original[name])
        return

    if screen_only:
        confirmation_maps = confirmations[0][0]
        assert len(confirmation_maps) == 4 and set(confirmation_maps).isdisjoint(screen_maps)
        assert confirmations == [
            (confirmation_maps, (0, 0, 0)), (confirmation_maps, (0, 2, 0)), (confirmation_maps, (2, 0, 0)),
        ]
        confirmation = selection["confirmation"]
        assert confirmation["map_seeds"] == list(confirmation_maps)
        assert confirmation["finalists"] == ["fit-02-value", "fit-02-policy"]
        assert selection["selected_variant"] == "fit-02-policy"
        assert saves == [proposal_path] and not arena and "policy_arena" not in report
        assert report["reason"] == "candidate_screen_complete"
        assert not report["policy_accepted"] and report["policy_checkpoint"] is None
        assert report["proposal_checkpoint"] == str(proposal_path)
        assert report["arena_maps"] == []
        with sqlite3.connect(seed_ledger) as database:
            assert database.execute("SELECT COUNT(*) FROM maps WHERE split = 'mcts_policy_arena'").fetchone()[0] == 0
        for name, weight in candidate.state_dict().items():
            torch.testing.assert_close(weight, original[name])
        return

    arena_maps = arena[0][1]
    assert set(screen_maps).isdisjoint(arena_maps)
    assert arena == [
        ("incumbent raw", arena_maps, (0, 0, 0)), ("incumbent MCTS", arena_maps, (0, 0, 0)),
        ("fitted raw", arena_maps, (0, 2, 0)), ("fitted MCTS", arena_maps, (0, 2, 0)),
    ]
    assert saves == [proposal_path, checkpoint_path]
    assert selection["common_terminal_maps"] == list(screen_maps[1:])
    assert selection["selected_variant"] == "fit-02-value"
    assert report["policy_accepted"] and report["policy_checkpoint"] == str(checkpoint_path)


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
    train_maps, _, _, previous_arena = curriculum._reserve_maps(ledger, 101, 101, settings)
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
        candidate, torch.nn.Module(), training, MCTSConfig(), replace(replay_only, policy_fit_attempts=2),
        proposal=proposal, **options,
    )
    assert fitted == [2]
    assert len(seen) == 8 and len(set(seen[4:])) == 1
    assert set(report["arena_maps"]).isdisjoint(retest["arena_maps"])
    assert "candidate_selection" not in retest
    assert retest["reason"] == report["reason"]


@pytest.mark.parametrize(
    "confirmation_gain, arena_win",
    [(-0.25, False), (0.0, False), (0.25, False), (0.25, True)],
)
def test_positive_confirmation_runs_existing_arena_on_fifty_fresh_maps(
    monkeypatch, tmp_path, confirmation_gain, arena_win,
):
    candidate = torch.nn.Module()
    candidate.config = None
    candidate.shared_action_policy = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        candidate.shared_action_policy.weight.zero_()
    proposal_path = tmp_path / "proposal.pt"
    checkpoint_path = tmp_path / "accepted.pt"
    ledger = tmp_path / "maps.sqlite"
    arena_calls = []
    saved = []

    def collect(model, opponent, training, mcts, maps, **kwargs):
        target = TurnPlanPolicyTarget(torch.ones(2, 1), torch.tensor([0.3, 0.7]), 1)
        return [target] * len(maps), {"valid": True, "target_map_seeds": list(maps)}

    def fit(model, replay, **options):
        return {"weight": torch.ones_like(model.shared_action_policy.weight)}, {"updates": 1}

    def play(model, opponent, training, mcts, maps, *, model_a_label, model_a_uses_mcts, **kwargs):
        if model_a_label.startswith("screen "):
            scores = (1.0, 1.0) if model_a_label != "screen incumbent" else (0.0, 1.0)
        elif model_a_label.startswith("confirm "):
            scores = (0.0, 1.0) if model_a_label == "confirm incumbent" else (0.5, 0.5 + 2 * confirmation_gain)
        else:
            assert proposal_path.is_file()
            arena_calls.append((model_a_label, model_a_uses_mcts, maps))
            scores = (1.0, 1.0) if arena_win and model_a_label == "fitted MCTS" else (0.0, 1.0)
        return _play_scores(maps, scores)

    def save(path, model, config):
        assert model.shared_action_policy.weight.item() == 1
        path.touch()
        saved.append(path)

    monkeypatch.setattr(curriculum, "collect_mcts_policy_pairs", collect)
    monkeypatch.setattr(curriculum, "fit_turn_plan_policy", fit)
    monkeypatch.setattr(curriculum, "run_paired_pool_arm", play)
    monkeypatch.setattr(curriculum, "save_model", save)
    report = curriculum.run_mcts_policy_round(
        candidate, torch.nn.Module(), TrainingConfig(seed=101), MCTSConfig(simulations=2, particles=1),
        curriculum.MCTSPolicyCurriculum(
            collection_maps=2, minimum_positive_positions=2, policy_fit_attempts=2, candidate_screen_maps=4,
            candidate_screen_finalists=1, candidate_confirmation_maps=4, arena_maps=50, minimum_arena_maps=45,
            arena_on_positive_screen=True,
        ),
        evaluation_seed=101, seed_ledger=ledger, run_directory=tmp_path, replay_directory=tmp_path,
        replay_identity={}, pool_options={}, checkpoint_path=checkpoint_path,
    )
    selection = report["candidate_selection"]
    assert selection["selected_gain"] == confirmation_gain
    assert selection["variants"][0]["gain"] == 0.5
    assert report["proposal_checkpoint"] == str(proposal_path)
    with sqlite3.connect(ledger) as database:
        reserved_arena = {
            seed for (seed,) in database.execute("SELECT seed FROM maps WHERE split = 'mcts_policy_arena'")
        }

    if confirmation_gain <= 0.0:
        assert report["reason"] == "candidate_confirmation_no_positive_gain"
        assert not arena_calls and not reserved_arena and not report["arena_maps"]
        assert "policy_arena" not in report and not report["policy_accepted"]
    else:
        arena_maps = tuple(report["arena_maps"])
        assert len(arena_maps) == len(reserved_arena) == 50 and set(arena_maps) == reserved_arena
        assert reserved_arena.isdisjoint(report["collection_maps"])
        assert reserved_arena.isdisjoint(selection["map_seeds"])
        assert reserved_arena.isdisjoint(selection["confirmation"]["map_seeds"])
        assert arena_calls == [
            ("incumbent raw", False, arena_maps), ("incumbent MCTS", True, arena_maps),
            ("fitted raw", False, arena_maps), ("fitted MCTS", True, arena_maps),
        ]
        arena = report["policy_arena"]
        assert arena["minimum_terminal_maps"] == 45
        assert all(len(games) == 100 for games in arena["games"].values())
        assert report["policy_accepted"] == arena_win
        assert report["reason"] == ("arena_passed" if arena_win else "gameplay_gain_not_confirmed")
    assert saved == ([proposal_path, checkpoint_path] if arena_win else [proposal_path])
    assert candidate.shared_action_policy.weight.item() == float(arena_win)


def test_joint_mcts_replay_runs_ten_blocks_and_rolls_back_moments(monkeypatch, tmp_path):
    candidate = torch.nn.Module()
    candidate.config = None
    with torch.no_grad():
        for name in ("shared_action_policy", "value_head", "belief_heads"):
            head = torch.nn.Linear(1, 1, bias=False)
            head.weight.zero_()
            candidate.add_module(name, head)
    original = curriculum.joint_mcts_head_state(candidate)
    reply = VerifiedTurnReplyConfig()
    ledger = tmp_path / "maps.sqlite"
    settings = curriculum.MCTSPolicyCurriculum(
        collection_maps=2, minimum_positive_positions=2, policy_fit_blocks=10, candidate_screen_maps=4,
        replay_only=True, screen_only=True,
    )
    train_maps, _, _, _ = curriculum._reserve_maps(ledger, 101, 201, replace(settings, replay_only=False))
    identity = curriculum._fingerprint({
        "candidate": curriculum.model_fingerprint(candidate),
        "verified_turn_reply": {"max_reply_actions": 64, "max_next_turn_actions": 32, "min_gain": 0.05},
    })
    target = TurnPlanPolicyTarget(torch.ones(2, 4), torch.tensor([0.3, 0.7]), 1)
    curriculum._policy_replay(ledger, identity, [target, target], train_maps, train_maps)
    auxiliary = [SimpleNamespace(value_loss_weight=1, hidden_mask=np.ones(1, dtype=bool), map_seed=train_maps[0])]
    starts, screens, saved = [], [], []

    def fit(model, policy, training_auxiliary, training, *, optimizer_state, optimizer_state_out, **kwargs):
        assert len(policy) == 2 and training_auxiliary is auxiliary
        start = model.shared_action_policy.weight.item()
        starts.append((start, None if optimizer_state is None else optimizer_state["block"]))
        block = len(starts)
        optimizer_state_out["block"] = block
        return {name: torch.full_like(weight, block) for name, weight in original.items()}, {"updates": 1}

    def play(model, opponent, training, mcts, maps, *, model_a_label, model_a_uses_mcts, **kwargs):
        assert model_a_uses_mcts and set(maps).isdisjoint(train_maps)
        screens.append((model_a_label, maps))
        if model_a_label == "screen block-02-joint":
            return _play_scores(maps, (0.0, 0.0))
        wins = model_a_label.endswith("-joint")
        return _play_scores(maps, (float(wins), 1.0))

    def save(path, model, config):
        saved.append(path)
        for weight in curriculum.joint_mcts_head_state(model).values():
            torch.testing.assert_close(weight, torch.full_like(weight, 10))
        path.touch()

    monkeypatch.setattr(curriculum, "joint_aux_replay", lambda *args: auxiliary)
    monkeypatch.setattr(curriculum, "fit_joint_mcts_heads", fit)
    monkeypatch.setattr(curriculum, "run_paired_pool_arm", play)
    monkeypatch.setattr(curriculum, "save_model", save)
    report = curriculum.run_mcts_policy_round(
        candidate, torch.nn.Module(), TrainingConfig(seed=101), MCTSConfig(simulations=64, particles=2), settings,
        evaluation_seed=201, seed_ledger=ledger, run_directory=tmp_path, replay_directory=tmp_path,
        replay_identity={}, pool_options={"verified_turn_reply": reply}, checkpoint_path=tmp_path / "accepted.pt",
    )
    assert starts == [(0, None), (1, 1), (1, 1)] + [(block, block) for block in range(3, 10)]
    selection = report["candidate_selection"]
    assert [row["action"] for row in selection["blocks"][:3]] == ["improved", "rollback_regression", "safe_continue"]
    expected_variants = {
        f"block-{block:02d}-{scope}"
        for block in range(1, 11)
        for scope in (("joint", "policy", "value", "belief") if block in (5, 10) else ("joint",))
    }
    assert {row["variant"] for row in selection["variants"]} == expected_variants
    assert len(screens) == 17 and {maps for _, maps in screens} == {tuple(selection["map_seeds"])}
    assert selection["selected_variant"] == "block-10-joint"
    assert report["reason"] == "candidate_screen_complete" and not report["policy_accepted"]
    assert report["arena_maps"] == [] and saved == [tmp_path / "proposal.pt"]
    torch.testing.assert_close(curriculum.joint_mcts_head_state(candidate), original)
