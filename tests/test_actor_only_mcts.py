import numpy as np
import pytest
import torch

from polybot.config import MCTSConfig, ModelConfig, TrainingConfig
from polybot.data.full_actions import exact_self_play_pool
from polybot.models.policy_value_belief import PolicyValueBeliefNet
from polybot.training.routed_self_play_pool import RoutedPoolSearch


def _play_public(search, request, action):
    search.step_public_policy(np.array([action], dtype=np.int32), request["state_id"].copy(), request)
    assert request["action_valid"][0]


@pytest.mark.parametrize(("skip_failed_fixed_pairs", "three_turn"), [(False, False), (True, False), (True, True)])
def test_native_fixed_map_evaluation_can_isolate_a_belief_failure(
    monkeypatch, capsys, skip_failed_fixed_pairs, three_turn,
):
    from polybot.evaluation.verified_turn_reply import VerifiedTurnReplyConfig
    from polybot.training import routed_self_play_pool as routed

    model = PolicyValueBeliefNet(ModelConfig(
        d_model=16, transformer_layers=1, attention_heads=4, belief_decoder_layers=1,
        action_encoder_dim=16, action_encoder_heads=4, action_latent_count=4,
    )).eval()
    search_with_recovery = routed._evaluation_search_with_recovery
    searches = 0
    failing_player = None

    def fail_one_pair(search, request, active, **kwargs):
        nonlocal searches, failing_player
        searches += 1
        if searches == 2:
            failing_player = int(request["to_play"][0])
            raise routed.BeliefRecoveryRequired(np.array([0]), "test fixed-map belief mismatch")
        if searches == 3:
            np.testing.assert_array_equal(active, [False, False, True, True])
        if searches > 3:
            np.testing.assert_array_equal(active, [True, True])
        return search_with_recovery(search, request, active, **kwargs)

    def conservative_beliefs(search, request, rows, particle_count, *_args):
        return search._actor_conservative_particles(request, rows, particle_count)

    monkeypatch.setattr(routed, "_evaluation_search_with_recovery", fail_one_pair)
    monkeypatch.setattr(RoutedPoolSearch, "_actor_particles", conservative_beliefs)
    games, actions = [], []
    mcts = MCTSConfig(simulations=64, particles=2) if three_turn else MCTSConfig(simulations=2, particles=1)
    summary = routed.evaluate_matches_pool(
        model, model, TrainingConfig(device="cpu", max_moves=2), mcts,
        6, num_threads=1, max_envs=4, belief_retries=0,
        map_seeds=(1827452149, 1827452149, 1827452150, 1827452150, 1827452151, 1827452151),
        replace_failed_pairs=False, skip_failed_fixed_pairs=skip_failed_fixed_pairs,
        model_b_uses_mcts=False, game_callback=games.append, model_a_label="fitted MCTS",
        verified_turn_reply=VerifiedTurnReplyConfig() if three_turn else None,
        action_callback=lambda _indices, _request, choices: actions.append(choices.copy()),
    )
    log = capsys.readouterr().err
    assert not summary["valid"]
    assert summary["planned_games"] == 6
    assert summary["discarded_evaluation_pairs"] == 1
    assert summary["evaluation_replacement_events"] == []
    if skip_failed_fixed_pairs:
        assert summary["partial_evaluation"]
        assert summary["completed_games"] == len(games) == 4
        assert summary["evaluated_map_seeds"] == [1827452150] * 2 + [1827452151] * 2
        event, = summary["evaluation_skipped_pair_events"]
        assert event["game_indices"] == [0, 1]
        assert event["moves"] == [1, 1]
        assert event["failed_positions"] == [
            {"env_id": 0, "game_index": 0, "map_seed": 1827452149, "move": 1, "player": failing_player},
        ]
        assert f"arm=fitted MCTS | seed=1827452149 | move=1 | player={failing_player} | game=0" in log
        assert log.count("pair_skipped | reason=test fixed-map belief mismatch") == 1
        assert [(game["map_seed"], game["model_a_player"]) for game in games] == [
            (1827452150, 0), (1827452150, 1), (1827452151, 0), (1827452151, 1),
        ]
        assert len(actions) == 4
        assert np.all(actions[0] >= 0)
        assert np.all(actions[1][:2] == -1)
        assert np.all(actions[1][2:] >= 0)
        assert all(np.all(choices >= 0) for choices in actions[2:])
    else:
        assert summary["completed_games"] == 0
        assert not games
        assert len(actions) == 1
        assert "pair_skipped" not in log


def test_verified_training_keeps_exhausted_action_mismatch_as_private_label(monkeypatch):
    from polybot.evaluation.verified_turn_reply import VerifiedTurnReply, VerifiedTurnReplyConfig
    from polybot.training import routed_self_play_pool as routed

    model = PolicyValueBeliefNet(ModelConfig(
        d_model=16, transformer_layers=1, attention_heads=4, belief_decoder_layers=1,
        action_encoder_dim=16, action_encoder_heads=4, action_latent_count=4,
    )).eval()
    native_search = routed._evaluation_search_with_recovery
    calls = 0
    captures = []

    def end_turn_policy(_search, request, rows):
        policy = ((request["action_id"] == 0) & request["action_mask"]).astype(np.float32)
        return policy, np.zeros(len(policy), dtype=np.float32)

    def diagnostic(request, row):
        tile = int(np.flatnonzero(request["map_tokens"][row, :, 0] == 0)[0])
        return {
            "env_id": row, "player": int(request["to_play"][row]), "reason": "legal_action_mismatch",
            "extra_actions": [{"target_index": tile}],
        }

    def search_with_one_failure(search, request, active, **kwargs):
        nonlocal calls
        calls += 1
        mask = kwargs["mcts_mask"]
        if calls == 2:
            np.testing.assert_array_equal(mask, [False, True, False, True])
            # Slots 0 and 3 supply unrelated diagnostics. Only the exhausted
            # candidate in slot 1 may become an example from the skipped pair.
            raise routed.BeliefRecoveryRequired(
                np.array([1]), "exhausted", [diagnostic(request, row) for row in (0, 1, 3)],
            )
        root, failures = native_search(search, request, active, **kwargs)
        root["policy"][:] = (root["action_id"] == 0) & root["action_mask"]
        if calls == 1:
            search._capture_engine_action_constraints(
                [diagnostic(request, 0), diagnostic(request, 1)], mask, request["to_play"], request, reset=False,
            )
        return root, failures

    def conservative_beliefs(search, request, rows, particle_count, *_args):
        worlds = search._actor_conservative_particles(request, rows, particle_count)
        for selected, row in enumerate(rows):
            tile = np.flatnonzero(request["map_tokens"][row, :, 0] == 0)[-1]
            worlds[selected, 1, tile, 19] = 4
        return worlds

    def capture(indices, request, active, read_targets):
        tiles = request["engine_action_constraint_tiles"]
        scores = request["engine_action_constraint_scores"]
        failed = request["engine_action_constraint_failed"]
        assert tiles.dtype == np.bool_ and scores.dtype == np.float32
        assert not (tiles & (request["map_tokens"][..., 0] != 0)).any()
        assert not tiles[request["agent_id"] != 0].any()
        assert read_targets().shape == request["map_tokens"].shape
        captures.append((indices[active].tolist(), np.flatnonzero(tiles.any(axis=1)).tolist(), scores.tolist(),
                         np.flatnonzero(failed).tolist()))

    def public_action(_indices, request, _actions):
        assert not any(name.startswith("engine_action_constraint_") for name in request)

    monkeypatch.setattr(RoutedPoolSearch, "direct_policy_value", end_turn_policy)
    monkeypatch.setattr(RoutedPoolSearch, "_actor_particles", conservative_beliefs)
    monkeypatch.setattr(routed, "_evaluation_search_with_recovery", search_with_one_failure)
    monkeypatch.setattr(VerifiedTurnReply, "refine", lambda _self, _request, _root, active, *_: np.zeros_like(active))
    summary = routed.evaluate_matches_pool(
        model, model, TrainingConfig(device="cpu", max_moves=2), MCTSConfig(simulations=64, particles=2), 4,
        num_threads=1, max_envs=4, belief_retries=0,
        map_seeds=(1827452149, 1827452149, 1827452150, 1827452150),
        replace_failed_pairs=False, skip_failed_fixed_pairs=True, model_b_uses_mcts=False,
        verified_turn_reply=VerifiedTurnReplyConfig(), action_callback=public_action,
        training_position_callback=capture,
    )
    assert summary["partial_evaluation"] and summary["completed_games"] == 2
    assert summary["three_turn_checked_belief_roots"] == 4
    assert summary["three_turn_two_distinct_belief_roots"] == 3
    assert captures == [
        ([0, 1, 2, 3], [0], [2.0, 0.0, 0.0, 0.0], []),
        ([1], [1], [0.0, 2.0, 0.0, 0.0], [1]),
        ([2, 3], [], [0.0, 0.0, 0.0, 0.0], []),
    ]


def test_hidden_opponent_move_cannot_change_routed_leaf():
    model = PolicyValueBeliefNet(ModelConfig(
        d_model=16, transformer_layers=1, attention_heads=4, belief_decoder_layers=1,
        action_encoder_dim=16, action_encoder_heads=4, action_latent_count=4,
    )).eval()
    search = RoutedPoolSearch(
        TrainingConfig(device="cpu"), MCTSConfig(simulations=2, particles=1), [model, model],
        num_envs=1, num_threads=1, max_pending_leaves=1, visible_action_history=32,
        belief_retries=0, seed=2110038415,
    )
    snapshots = []
    for unseen_move in (5016, 5017):
        request = search.reset(np.array([2110038415]), np.array([[0, 1]]))
        for action in (0, unseen_move, 0):
            _play_public(search, request, action)
        actor_maps = search._actor_conservative_particles(request, np.array([0]), 1)
        recorded_leaves = []
        expand = search._expand_leaves

        def observe_or_force_end_turn(batch, count, prior_scale):
            if search._capture_root_candidates:
                action_mask = batch["action_mask"][:count].astype(bool)
                end_turn = action_mask & (batch["action_id"][:count] == 0)
                logits = np.where(end_turn, 0.0, -100.0).astype(np.float32)
                search.pool.expand_and_backup(batch["leaf_id"][:count], logits, np.zeros(count, dtype=np.float32))
            else:
                recorded_leaves.append({name: array.copy() for name, array in batch.items()})
                expand(batch, count, prior_scale)

        search._expand_leaves = observe_or_force_end_turn
        try:
            search.search_actor_worlds(request, actor_maps, np.ones(1, dtype=bool), root_temperature=0.0)
        finally:
            search._expand_leaves = expand
        snapshots.append((
            {name: array.copy() for name, array in request.items()}, actor_maps, recorded_leaves[0],
        ))

    before, after = snapshots
    for name in ("map_tokens", "state", "player_scores", "action_id", "action_features",
                 "visible_action_history", "visible_action_history_mask"):
        np.testing.assert_array_equal(before[0][name], after[0][name])
        np.testing.assert_array_equal(before[2][name], after[2][name])
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2]["to_play"].tolist() == [1]


def test_native_actor_search_and_raw_step_have_disjoint_lifecycles():
    from PolyEnv import SelfPlayPool

    if not hasattr(SelfPlayPool, "submit_actor_beliefs"):
        pytest.skip("requires the actor-only PolyEnv integration patch")
    pool = exact_self_play_pool(
        SelfPlayPool, num_envs=2, num_threads=1, auto_reset=False, visible_action_history=32,
    )
    request = pool.reset(seeds=np.array([2110038415, 2110038416], dtype=np.uint32))
    state_ids = request["state_id"].copy()
    actor_maps = pool.legacy_step_snapshot(state_ids, request)
    public_scores = request["player_scores"].copy()
    actor_maps[1].fill(-999)  # intentionally invalid, but the second row will play raw
    mask = np.array([1, 0], dtype=np.uint8)
    with pytest.raises(ValueError, match="current-observer"):
        pool.submit_beliefs(state_ids, actor_maps[:, None])
    pool.submit_actor_beliefs(state_ids, actor_maps, mask)
    leaves = pool.select_leaves(max_leaves=2)
    np.testing.assert_array_equal(leaves["env_id"], [0])
    np.testing.assert_array_equal(leaves["player_scores"], public_scores[:1])
    np.testing.assert_array_equal(leaves["event_features"], request["event_features"][:1])
    pool.expand_and_backup(leaves["leaf_id"], np.zeros(leaves["action_mask"].shape, dtype=np.float32),
                           np.zeros(1, dtype=np.float32))
    pool.clear_actor_search(state_ids)
    assert not pool.search_active
    pool.step_public_into_checked(np.zeros(2, dtype=np.int32), state_ids, request)
    assert request["action_valid"].all()
    assert np.all(request["state_id"] != state_ids)
    with pytest.raises(ValueError, match="stale"):
        pool.step_public_into_checked(np.zeros(2, dtype=np.int32), state_ids, request)


@pytest.mark.parametrize("capture_traces", [False, True])
def test_verified_three_turn_publishes_alternative_even_when_raw_is_played(monkeypatch, capture_traces):
    from PolyEnv import SelfPlayPool

    from polybot.evaluation.verified_turn_reply import VerifiedTurnReply, VerifiedTurnReplyConfig
    from polybot.training import routed_self_play_pool as routed

    if not hasattr(SelfPlayPool, "submit_actor_beliefs"):
        pytest.skip("requires the actor-only PolyEnv integration patch")
    model = PolicyValueBeliefNet(ModelConfig(
        d_model=16, transformer_layers=1, attention_heads=4, belief_decoder_layers=1,
        action_encoder_dim=16, action_encoder_heads=4, action_latent_count=4,
    )).eval()
    native_search = routed._evaluation_search_with_recovery
    masks, decisions, comparisons, played = [], [], [], []

    def raw_end_turn(_search, request, rows):
        legal = request["action_mask"].astype(bool)
        policy = ((request["action_id"] == 0) & legal).astype(np.float32)
        return policy, np.zeros(len(legal), dtype=np.float32)

    def force_native_alternative(search, request, active, **kwargs):
        mask = kwargs["mcts_mask"]
        masks.append(mask.tolist())
        root, failures = native_search(search, request, active, **kwargs)
        for row in np.flatnonzero(mask):
            column = np.flatnonzero(root["action_mask"][row] & (root["action_id"][row] > 0))[0]
            root["policy"][row].fill(0)
            root["policy"][row, column] = 1
            root["visit_count"][row, column] = 1
        return root, failures

    def approve_one_seat(self, request, root, active, selected, particles, raw_policy):
        mask = self.search_mask(request, active)
        self.comparison_columns.fill(-1)
        self.comparison_columns[mask] = selected[mask]
        self.comparison_traces.clear()
        if self.capture_plan_traces:
            for row in np.flatnonzero(mask):
                self.comparison_traces[int(row)] = (((0, 7), (int(root["action_id"][row, selected[row]]), 8)),) * 2
        approved = mask & (request["to_play"] == 0)
        declined = np.flatnonzero(mask & ~approved)
        selected[declined] = raw_policy[declined].argmax(axis=1)
        return approved

    def compare(context, _request, row, raw, alternate, _particles, **kwargs):
        assert kwargs == ({"plan_traces": (((raw, 7), (alternate, 8)),) * 2} if capture_traces else {})
        comparisons.append((context["game_index"], context["move"], raw, alternate))

    monkeypatch.setattr(RoutedPoolSearch, "direct_policy_value", raw_end_turn)
    monkeypatch.setattr(RoutedPoolSearch, "_actor_particles",
                        lambda search, request, rows, count, *_: search._actor_conservative_particles(request, rows, count))
    monkeypatch.setattr(routed, "_evaluation_search_with_recovery", force_native_alternative)
    monkeypatch.setattr(VerifiedTurnReply, "refine", approve_one_seat)
    summary = routed.evaluate_matches_pool(
        model, model, TrainingConfig(device="cpu", max_moves=3), MCTSConfig(simulations=64, particles=2), 2,
        num_threads=1, max_envs=2, belief_retries=0, map_seeds=(2110038415, 2110038415),
        replace_failed_pairs=False, model_b_uses_mcts=False, verified_turn_reply=VerifiedTurnReplyConfig(),
        belief_decision_callback=lambda context, _request, row, raw, selected, _particles: decisions.append(
            (context["game_index"], context["move"], raw, selected),
        ),
        belief_comparison_callback=compare, capture_verified_plan_traces=capture_traces,
        action_callback=lambda _indices, _request, actions: played.append(actions.tolist()),
    )
    assert summary["valid"] and summary["completed_games"] == 2
    assert masks[:2] == [[True, False], [False, True]]
    assert decisions == [(0, 0, 0, played[0][0])]
    first, declined = comparisons
    assert first == decisions[0]
    assert declined[:3] == (1, 1, 0) and declined[3] != 0
    assert played[0][0] != 0 and played[1] == [0, 0]
