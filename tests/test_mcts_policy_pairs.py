from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from polybot.config import MCTSConfig, ModelConfig, TrainingConfig
from polybot.models.policy_value_belief import PolicyValueBeliefNet
from polybot.training import mcts_policy_pairs as policy
from polybot.training.routed_self_play_pool import RoutedPoolSearch
from polybot.training.turn_plan_policy import TurnPlanPolicyTarget


def _target():
    return TurnPlanPolicyTarget(torch.zeros(2, 4), torch.tensor([0.75, 0.25]), 1)


def test_policy_pairs_reject_incomplete_and_conflicting_evidence():
    target = _target()
    pair = policy._Pair((91, 1, 1, 15), 10, 11, target, ((None, None), (None, None)))
    outcomes = {}
    for particle in range(2):
        key = (*pair.key, particle)
        for repeat in range(2):
            outcomes[key, 0, repeat] = -1
            outcomes[key, 1, repeat] = 1
    examples, report = policy._paired_results([pair], outcomes, 2, 2)
    assert examples == [target]
    assert report[0]["completed_repeats"] == 4
    assert report[0]["mean_wdl_gain"] == 2

    key = (*pair.key, 1)
    outcomes[key, 0, 0] = 1
    outcomes[key, 1, 0] = -1
    del outcomes[key, 1, 1]
    examples, report = policy._paired_results([pair], outcomes, 2, 2)
    assert not examples
    assert report[0]["reason"] == "search_advantage_unconfirmed"
    assert report[0]["terminal_scores_by_hypothesis"][1][1] == [-1, None]
    del outcomes[key, 1, 0]
    examples, report = policy._paired_results([pair], outcomes, 2, 2)
    assert not examples
    assert report[0]["reason"] == "insufficient_complete_rollouts"


@pytest.mark.parametrize(("world_gains", "reason", "preference"), [
    (([2, 0, 0], [1, 1, None]), "search_advantage_confirmed", 1.0),
    (([-2, 0, 0], [-1, -1, None]), "raw_advantage_confirmed", 0.0),
    (([2, 2, 2], [-1, None, None]), "conflicting_hypotheses", None),
    (([0, 0, 0], [0, 0, 0]), "branch_advantage_unconfirmed", None),
    (([2, 2, 2], [None, None, None]), "insufficient_complete_rollouts", None),
])
def test_three_turn_policy_labels_both_directions_on_complete_agreeing_worlds(world_gains, reason, preference):
    pair = policy._Pair((91, 1, 1, 15), 10, 11, replace(_target(), comparison_index=0),
                        ((None, None), (None, None)))
    scores = {-2: (1, -1), -1: (1, 0), 0: (1, 1), 1: (0, 1), 2: (-1, 1)}
    outcomes = {
        ((*pair.key, world), branch, repeat): score
        for world, gains in enumerate(world_gains) for repeat, gain in enumerate(gains) if gain is not None
        for branch, score in enumerate(scores[gain])
    }
    examples, report = policy._paired_results([pair], outcomes, 3, 3, learn_preferences=True)
    assert report[0]["reason"] == reason
    if preference is None:
        assert not examples
    else:
        target, = examples
        assert target.index == 1 and target.comparison_index == 0
        assert target.preference == pytest.approx(preference)
        assert target.preference_weight == pytest.approx((2 / 3 + 1) / 8)


def test_three_turn_collection_routes_raw_wins_into_policy_replay(monkeypatch):
    models = torch.nn.Linear(4, 1), torch.nn.Linear(4, 1)
    settings = SimpleNamespace(positions_per_game=1, hypotheses=2, rollout_repeats=3, rollout_max_actions=20,
                               rollout_temperature=0.5, minimum_paired_repeats=3)

    def play(*args, **kwargs):
        assert kwargs.get("belief_decision_callback") is None
        collector = kwargs["belief_comparison_callback"].__self__
        branches = (SimpleNamespace(terminal=1), SimpleNamespace(terminal=-1))
        target = replace(_target(), comparison_index=0)
        collector.samples[0][0] = policy._Pair((91, 0, 0, 3), 10, 11, target, (branches, branches))
        return {"valid": True, "completed_games": 2}

    monkeypatch.setattr(policy, "evaluate_matches_pool", play)
    examples, report = policy.collect_mcts_policy_pairs(
        *models, TrainingConfig(), MCTSConfig(simulations=64, particles=2), [91], settings=settings,
        pool_options={"max_envs": 2, "verified_turn_reply": object()},
    )
    assert report["target_map_seeds"] == [91] and report["raw_preferred"] == 1
    assert examples[0].preference == 0.0


def _collect_adaptive_labels(monkeypatch, patterns, tie_fraction):
    models = torch.nn.Linear(4, 1), torch.nn.Linear(4, 1)
    settings = SimpleNamespace(
        positions_per_game=len(patterns), hypotheses=2, rollout_repeats=3, rollout_max_repeats=6,
        rollout_tie_extension_fraction=tie_fraction, rollout_max_actions=20, rollout_temperature=0.5,
        minimum_paired_repeats=3, rollout_batch_size=16,
    )
    target = replace(_target(), comparison_index=0)
    leaf = SimpleNamespace(terminal=None)
    branches = (leaf, leaf)
    calls = []

    def play(*args, **kwargs):
        collector = kwargs["belief_comparison_callback"].__self__
        for slot, move in enumerate(patterns):
            collector.samples[0][slot] = policy._Pair(
                (91, 0, 0, move), 10, 11, target, (branches, branches),
            )
        return {"valid": True, "completed_games": 2}

    def rollout(models, jobs, **kwargs):
        assert kwargs["batch_size"] == 16 and kwargs["refill"]
        scores_by_gain = {-2: (1, -1), -1: (1, 0), 0: (1, 1), 1: (0, 1), 2: (-1, 1)}
        call = {(key, branch, repeat) for key, branch, repeat, _ in jobs}
        assert len(call) == len(jobs)
        calls.append(call)
        outcomes = {}
        for key, branch, repeat in call:
            move, hypothesis = key[-2:]
            gain = patterns[move][hypothesis][repeat]
            scores = (1, None) if gain is None else scores_by_gain[gain]
            outcomes[key, branch, repeat] = scores[branch]
        return outcomes

    monkeypatch.setattr(policy, "evaluate_matches_pool", play)
    monkeypatch.setattr(policy, "_rollout_values", rollout)
    examples, report = policy.collect_mcts_policy_pairs(
        *models, TrainingConfig(), MCTSConfig(simulations=64, particles=2), [91], settings=settings,
        pool_options={"max_envs": 2, "verified_turn_reply": object()},
    )
    return examples, report, calls


def _expected_jobs(moves, repeats):
    return {
        ((91, 0, 0, move, hypothesis), branch, repeat)
        for move in moves for hypothesis in range(2) for branch in range(2) for repeat in repeats
    }


def test_adaptive_rollouts_recheck_both_preferences_and_require_complete_worlds(monkeypatch):
    patterns = {
        # Stable MCTS preference and an initially unconfirmed raw preference.
        1: ([2, 2, 0, 0, 0, 0], [2, 2, 0, 0, 0, 0]),
        2: ([-2, 0, 0, -2, -2, 0], [0, 0, 0, -2, 0, 0]),
        # Contradictory worlds, including a formerly admitted MCTS target.
        3: ([2, 0, 0, 0, 0, 0], [-2, 0, 0, 0, 0, 0]),
        4: ([2, 0, 0, -2, -2, -2], [2, 0, 0, 0, 0, 0]),
        # Additional evidence reverses the initial MCTS preference.
        5: ([2, 0, 0, -2, -2, -2], [2, 0, 0, -2, -2, -2]),
        # One incomplete world gains enough evidence; another remains incomplete.
        6: ([2, 0, 0, 2, 0, 0], [None, None, 0, 2, 2, 0]),
        7: ([2, 2, 2, 2, 0, 0], [None, None, 0, None, None, 0]),
        # The world means agree, but a margin of one directional vote is weak.
        8: ([1, 1, 1, -1, -1, -1], [2, 0, 0, 0, 0, 0]),
        9: ([0, 0, 0, 2, 2, 2], [0, 0, 0, 2, 2, 2]),
    }
    examples, report, calls = _collect_adaptive_labels(monkeypatch, patterns, tie_fraction=0.0)

    # Each new repeat uses both branches on each original hypothesis. No repeat
    # is replayed with the old RNG key, and initial ties consume no extra budget.
    assert calls == [_expected_jobs(patterns, range(3)), _expected_jobs(range(1, 9), range(3, 6))]
    assert report["terminal_rollouts"]["simulated"] == sum(map(len, calls))
    preferences = {row["move"]: row["preference"] for row in report["pairs"] if "preference" in row}
    assert preferences == {1: 1.0, 2: 0.0, 5: 0.0, 6: 1.0}
    assert len(examples) == report["targets"] == 4
    assert report["mcts_preferred"] == report["raw_preferred"] == 2
    outcomes = {row["move"]: row for row in report["pairs"]}
    assert outcomes[1]["completed_repeats"] == 12
    assert outcomes[1]["preference_weight"] == pytest.approx(1 / 9)
    assert outcomes[7]["reason"] == "insufficient_complete_rollouts"
    assert outcomes[3]["reason"] == outcomes[4]["reason"] == "conflicting_hypotheses"
    assert outcomes[9]["completed_repeats"] == 6
    adaptive = report["adaptive_rollouts"]
    assert adaptive["enabled"]
    assert adaptive["initial_repeats"] == 3 and adaptive["max_repeats"] == 6
    assert adaptive["extended_pairs"] == 8
    assert adaptive["informative_pairs_extended"] == 6
    assert adaptive["incomplete_pairs_extended"] == 2
    assert adaptive["tied_pairs_extended"] == 0
    assert adaptive["initial_targets"] == 5
    assert adaptive["verified_targets"] == 4
    assert adaptive["rescued_targets"] == 2
    assert adaptive["dropped_targets"] == 3
    assert adaptive["reversed_targets"] == 1


@pytest.mark.parametrize("tie_fraction", [0.0, 1.0])
def test_adaptive_rollouts_respect_tied_pair_budget(monkeypatch, tie_fraction):
    patterns = {1: ([0, 0, 0, 2, 2, 2], [0, 0, 0, 2, 2, 2])}
    examples, report, calls = _collect_adaptive_labels(monkeypatch, patterns, tie_fraction=tie_fraction)
    expected = [_expected_jobs(patterns, range(3))]
    if tie_fraction:
        expected.append(_expected_jobs(patterns, range(3, 6)))
    assert calls == expected
    assert report["adaptive_rollouts"]["tied_pairs_extended"] == int(tie_fraction)
    assert report["adaptive_rollouts"]["rescued_targets"] == len(examples) == int(tie_fraction)
    if examples:
        assert examples[0].preference == 1.0


def test_policy_collection_keeps_other_chunks_and_pairs_seeds_with_each_hypothesis(monkeypatch):
    candidate, opponent = torch.nn.Linear(4, 1), torch.nn.Linear(4, 1).eval()
    settings = SimpleNamespace(positions_per_game=1, hypotheses=2, rollout_repeats=2, rollout_max_actions=20,
                               rollout_temperature=0.5, minimum_paired_repeats=2, rollout_batch_size=16)
    target = _target()
    leaf = SimpleNamespace(terminal=None)
    stored = []

    def capture(self, context, *args):
        seed, offset = context["map_seed"], self.game_offset
        pair = policy._Pair((seed, offset, 0, 3), 10, 11, target, ((leaf, leaf), (leaf, leaf)))
        self.samples[0][0] = pair
        stored.append(pair)

    def play(a, b, training, mcts, games, **kwargs):
        assert not a.training and not b.training
        seed = kwargs["map_seeds"][0]
        assert kwargs["map_seeds"] == [seed, seed]
        assert kwargs["model_a_uses_mcts"] and not kwargs["model_b_uses_mcts"]
        assert not kwargs["replace_failed_pairs"]
        assert kwargs["leaf_value_scale"] == 0.25
        kwargs["belief_decision_callback"]({"map_seed": seed})
        if seed == 91:
            return {"valid": False, "invalid_reason": "belief recovery failed", "completed_games": 0}
        return {"valid": True, "completed_games": games}

    def rollout(models, jobs, **kwargs):
        assert kwargs["batch_size"] == 16 and kwargs["refill"]
        assert [(key, branch, repeat) for key, branch, repeat, _ in jobs] == [
            ((*stored[1].key, particle), branch, repeat)
            for particle in range(2) for repeat in range(2) for branch in range(2)
        ]
        return {(key, branch, repeat): 1 if branch == 1 else -1 for key, branch, repeat, _ in jobs}

    monkeypatch.setattr(policy._PairCollector, "capture", capture)
    monkeypatch.setattr(policy, "evaluate_matches_pool", play)
    monkeypatch.setattr(policy, "_rollout_values", rollout)
    examples, report = policy.collect_mcts_policy_pairs(
        candidate, opponent, TrainingConfig(), MCTSConfig(), [91, 92], settings=settings,
        pool_options={"max_envs": 2, "leaf_value_scale": 0.25},
    )
    assert examples == [target]
    assert report["valid"] and report["target_map_seeds"] == [92]
    assert report["arena_chunks"][0]["invalid_reason"] == "belief recovery failed"
    assert report["counts"]["discarded_pairs"] == 1
    assert report["terminal_rollouts"]["batch_size"] == 16
    assert candidate.training and not opponent.training


def test_policy_collection_keeps_the_other_map_in_a_partially_failed_chunk(monkeypatch):
    models = torch.nn.Linear(4, 1), torch.nn.Linear(4, 1)
    settings = SimpleNamespace(positions_per_game=1, hypotheses=1, rollout_repeats=3, rollout_max_actions=20,
                               rollout_temperature=0.5, minimum_paired_repeats=3)
    target = _target()

    def play(*args, **kwargs):
        assert kwargs["skip_failed_fixed_pairs"] and not kwargs["replace_failed_pairs"]
        collector = kwargs["belief_decision_callback"].__self__
        for index, seed in ((0, 91), (2, 92)):
            branches = (SimpleNamespace(terminal=-1), SimpleNamespace(terminal=1))
            collector.samples[index][0] = policy._Pair((seed, index, 0, 3), 10, 11, target, (branches,))
        kwargs["action_callback"](np.arange(4), {}, np.array([4, 7, 0, 0]))
        return {
            "valid": False, "partial_evaluation": True, "completed_games": 2, "evaluated_map_seeds": [92],
            "evaluation_skipped_pair_events": [{"game_indices": [0, 1]}],
        }

    monkeypatch.setattr(policy, "evaluate_matches_pool", play)
    examples, report = policy.collect_mcts_policy_pairs(
        *models, TrainingConfig(), MCTSConfig(), [91, 92], settings=settings, pool_options={"max_envs": 4},
    )
    assert examples == [target] and report["target_map_seeds"] == [92]
    assert report["valid"] and report["counts"]["discarded_pairs"] == 1
    result, = report["arena_chunks"]
    assert result["skipped_pair_events"][0]["action_prefixes"] == [[4], [7]]


def test_joint_collection_keeps_true_results_per_observer_and_masks_truncation(monkeypatch):
    models = torch.nn.Linear(4, 1), torch.nn.Linear(4, 1)
    training = TrainingConfig()
    settings = SimpleNamespace(positions_per_game=1, hypotheses=1, rollout_repeats=3, rollout_max_actions=20,
                               rollout_temperature=0.5, minimum_paired_repeats=3)
    visible = np.zeros((4, 121, 24), dtype=np.int32)
    visible[:, 0, 0] = 1
    target = visible.copy()
    target[:, 1, 19] = 2
    request = {
        "map_tokens": visible, "state": np.zeros((4, 9), dtype=np.int32),
        "action_features": np.zeros((4, 2, 17), dtype=np.int32),
        "action_mask": np.array([[True, False]] * 4),
        "visible_action_history": np.zeros((4, 1, 12), dtype=np.int32),
        "visible_action_history_mask": np.ones((4, 1), dtype=bool),
    }
    truth_reads = 0

    def read_targets():
        nonlocal truth_reads
        truth_reads += 1
        return target

    def play(*args, **kwargs):
        capture = kwargs["training_position_callback"]
        capture(np.arange(4), request, np.zeros(4, dtype=bool), read_targets)
        assert truth_reads == 0
        for seat in (0, 1):
            request["to_play"] = np.full(4, seat)
            request["visible_action_history"][:, 0, 2] = seat + 5
            capture(np.arange(4), request, np.ones(4, dtype=bool), read_targets)
        record = kwargs["game_callback"]
        for index, seed, truncated in [(0, 91, 0), (2, 92, 0), (3, 92, 1)]:
            record({"game_index": index, "map_seed": seed, "winner_player": 1, "truncated": truncated})
        return {
            "valid": False, "partial_evaluation": True, "completed_games": 2, "evaluated_map_seeds": [92],
        }

    monkeypatch.setattr(policy, "evaluate_matches_pool", play)
    auxiliary = []
    examples, report = policy.collect_mcts_policy_pairs(
        *models, training, MCTSConfig(), [91, 92], settings=settings, pool_options={"max_envs": 4},
        auxiliary_out=auxiliary, auxiliary_positions_per_game=2,
    )
    assert not examples
    assert truth_reads == 2
    assert report["valid"]
    assert report["auxiliary"] == {
        "positions": 4, "terminal_positions": 2, "belief_positions": 4, "engine_action_constraint_positions": 0,
    }
    assert [(row.map_seed, row.player_id, row.value_target, row.value_loss_weight) for row in auxiliary] == [
        (92, 0, -1.0, 1.0), (92, 1, 1.0, 1.0),
        (92, 0, 0.0, 0.0), (92, 1, 0.0, 0.0),
    ]
    for row in auxiliary:
        assert row.policy_loss_weight == 0
        assert row.map_tokens[1, 19] == 0 and row.full_map_target[1, 19] == 2 and row.hidden_mask[1]
        assert row.action_history[0, 2] == row.player_id + 5
        assert len(row.action_categorical) == 1


def test_joint_collection_keeps_hard_training_roots_even_if_belief_rejects_the_pair(monkeypatch):
    models = torch.nn.Linear(4, 1), torch.nn.Linear(4, 1)
    training = TrainingConfig(engine_action_constraint_replay_fraction=0.5)
    settings = SimpleNamespace(positions_per_game=1, hypotheses=1, rollout_repeats=3, rollout_max_actions=20,
                               rollout_temperature=0.5, minimum_paired_repeats=3)
    observed = np.zeros((4, 121, 24), dtype=np.int32)
    observed[:, 0, 0] = 1
    target = observed.copy()
    target[:, 3, 19] = 4
    request = {
        "map_tokens": observed, "state": np.zeros((4, 9), dtype=np.int32),
        "to_play": np.array([0, 1, 0, 1]), "action_features": np.zeros((4, 2, 17), dtype=np.int32),
        "action_mask": np.array([[True, False]] * 4),
    }
    tiles = np.zeros_like(observed[..., 0], dtype=bool)
    tiles[[0, 2], 3] = True
    packet = {
        **request, "engine_action_constraint_tiles": tiles,
        "engine_action_constraint_scores": np.array([4.0, 0.0, 2.0, 0.0]),
    }

    def play(*args, **kwargs):
        capture = kwargs["training_position_callback"]
        rows = np.arange(4)
        capture(rows, packet, np.array([False, False, True, False]), lambda: target)
        for _ in range(24):
            capture(rows, request, np.ones(4, dtype=bool), lambda: target)
        capture(
            rows, {**packet, "engine_action_constraint_failed": np.array([True, True, False, False])},
            np.array([True, True, False, False]), lambda: target,
        )
        for index in (2, 3):
            kwargs["game_callback"]({"game_index": index, "map_seed": 92, "winner_player": 1, "truncated": False})
        return {"valid": False, "partial_evaluation": True, "completed_games": 2, "evaluated_map_seeds": [92]}

    monkeypatch.setattr(policy, "evaluate_matches_pool", play)
    auxiliary = []
    examples, report = policy.collect_mcts_policy_pairs(
        *models, training, MCTSConfig(), [91, 92], settings=settings, pool_options={"max_envs": 4},
        auxiliary_out=auxiliary, auxiliary_positions_per_game=2,
    )
    assert not examples
    assert report["auxiliary"] == {
        "positions": 5, "terminal_positions": 4, "belief_positions": 5, "engine_action_constraint_positions": 2,
    }
    skipped, = [row for row in auxiliary if row.map_seed == 91]
    focused, = [row for row in auxiliary if row.map_seed == 92 and row.engine_action_constraint_priority]
    assert skipped.value_loss_weight == skipped.policy_loss_weight == 0
    assert focused.value_loss_weight == 1 and focused.policy_loss_weight == 0
    for row, score in ((skipped, 4.0), (focused, 2.0)):
        assert row.engine_action_constraint_priority and row.engine_action_constraint_score == score
        assert np.flatnonzero(row.engine_action_constraint_tiles).tolist() == [3]
        assert row.map_tokens[3, 19] == 0 and row.full_map_target[3, 19] == 4


def test_joint_collection_reads_native_targets_during_masked_search(monkeypatch):
    from PolyEnv import SelfPlayPool

    if not hasattr(SelfPlayPool, "submit_actor_beliefs"):
        pytest.skip("requires the actor-only PolyEnv integration patch")
    model = PolicyValueBeliefNet(ModelConfig(
        d_model=16, transformer_layers=1, attention_heads=4, belief_decoder_layers=1,
        action_encoder_dim=16, action_encoder_heads=4, action_latent_count=4,
    )).eval()
    native_search = RoutedPoolSearch.search
    evaluate = policy.evaluate_matches_pool
    searches = []
    truth_with_active_forest = []

    def search(instance, request, active, **kwargs):
        root = native_search(instance, request, active, **kwargs)
        searches.append(instance)
        return root

    def verify_callback(*args, **kwargs):
        capture = kwargs["training_position_callback"]

        def verify(indices, request, active, read_targets):
            observed = request["map_tokens"].copy()

            def read():
                truth_with_active_forest.append(bool(searches[-1].pool.search_active))
                targets = read_targets()
                assert targets.shape == observed.shape
                assert np.any(targets[observed[..., 0] == 0] != observed[observed[..., 0] == 0])
                return targets

            capture(indices, request, active, read)
            np.testing.assert_array_equal(request["map_tokens"], observed)

        kwargs["training_position_callback"] = verify
        return evaluate(*args, **kwargs)

    monkeypatch.setattr(RoutedPoolSearch, "search", search)
    monkeypatch.setattr(RoutedPoolSearch, "_actor_particles",
                        lambda instance, request, rows, count, *_: instance._actor_conservative_particles(request, rows, count))
    monkeypatch.setattr(policy, "evaluate_matches_pool", verify_callback)
    settings = SimpleNamespace(positions_per_game=1, hypotheses=1, rollout_repeats=3, rollout_max_actions=1,
                               rollout_temperature=0.5, minimum_paired_repeats=3)
    auxiliary = []
    _, report = policy.collect_mcts_policy_pairs(
        model, model, TrainingConfig(device="cpu", max_moves=2),
        MCTSConfig(simulations=2, particles=1), [2110038415], settings=settings,
        pool_options={"max_envs": 2, "num_threads": 1, "belief_retries": 0, "visible_action_history": 4},
        auxiliary_out=auxiliary, auxiliary_positions_per_game=2,
    )
    assert report["valid"] and any(truth_with_active_forest)
    assert report["auxiliary"] == {
        "positions": 4, "terminal_positions": 0, "belief_positions": 4, "engine_action_constraint_positions": 0,
    }
    assert all(row.map_seed == 2110038415 and row.value_loss_weight == 0 for row in auxiliary)


def test_reservoir_replaces_opening_example_and_preserves_it_after_failed_capture(monkeypatch):
    legal = np.array([10, 11], dtype=np.int32)
    tiles = np.zeros((1, 24), dtype=np.int32)
    public = {"action_id": legal[None], "action_mask": np.ones((1, 2), bool), "map_tokens": tiles[None]}
    source = SimpleNamespace(
        current_player=lambda: 0,
        model_request_numpy=lambda: {"actions": {"action_id": legal}, "map_tokens": tiles, "obs": {}},
        clone=lambda: None,
    )
    monkeypatch.setattr(policy._PairCollector, "_source", lambda *args: source)
    monkeypatch.setattr(policy, "native_global_features", lambda *args: [[]])
    monkeypatch.setattr(policy, "global_features_from_obs", lambda *args: [])
    monkeypatch.setattr(policy, "encode_policy_target", lambda *args: _target())
    monkeypatch.setattr(policy, "_branch", lambda *args: None)
    settings = SimpleNamespace(positions_per_game=1, hypotheses=1)
    collector = policy._PairCollector(None, TrainingConfig(), [91], 0, settings, 0)
    collector.rngs[0] = SimpleNamespace(integers=lambda count: 0)
    context = {"game_index": 0, "seat": 0, "map_seed": 91}

    for move in (1, 100):
        collector.capture({**context, "move": move}, public, 0, 10, 11, [tiles])
    assert [pair.key[-1] for pair in collector.pairs] == [100]
    assert collector.counts["reservoir_replacements"] == 1
    collector.capture({**context, "move": 150}, public, 0, 10, 11, [])
    assert [pair.key[-1] for pair in collector.pairs] == [100]
