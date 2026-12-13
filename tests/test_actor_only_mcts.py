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
