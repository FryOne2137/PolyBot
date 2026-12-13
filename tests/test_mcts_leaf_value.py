import numpy as np
import pytest
import torch

from polybot.config import MCTSConfig, ModelConfig, TrainingConfig
from polybot.evaluation.mcts_diagnostics import _ReplayPosition, _position_fingerprint
from polybot.evaluation.public_rollouts import PublicRolloutPool
from polybot.models.policy_value_belief import PolicyValueBeliefNet
from polybot.planning.heuristic_policy import choose_teacher_action
from polybot.training.flat_value import EncodedValuePosition
from polybot.training.mcts_leaf_value import collect_mcts_leaf_value_positions
from polybot.training.routed_self_play_pool import RoutedPoolSearch


@pytest.mark.parametrize("max_moves, target", [(368, 1.0), (360, None)])
def test_actual_native_leaf_uses_its_own_terminal_result(monkeypatch, max_moves, target):
    from PolyEnv import GameEnv, SelfPlayPool

    if not hasattr(SelfPlayPool, "submit_actor_beliefs"):
        pytest.skip("requires the actor-only PolyEnv integration patch")
    config = TrainingConfig(device="cpu", seed=2137, max_moves=max_moves)
    mcts = MCTSConfig(simulations=2, particles=1)
    model = PolicyValueBeliefNet(ModelConfig(
        d_model=16, transformer_layers=1, attention_heads=4, belief_decoder_layers=1,
        action_encoder_dim=16, action_encoder_heads=4, action_latent_count=4,
    )).eval()
    forward = model.forward

    def capture_or_end_turn(*args, **kwargs):
        output = forward(*args, **kwargs)
        action_kind = args[2][..., 0]
        capture = (action_kind == 8) & (args[2][..., 9] == 14)
        output.policy_logits = torch.where(
            args[4], torch.where(capture, 100.0, torch.where(action_kind == 3, 50.0, -50.0)), -torch.inf,
        )
        return output

    monkeypatch.setattr(model, "forward", capture_or_end_turn)
    scalar = GameEnv(seed=config.seed, map_size=config.map_size)
    raw = PublicRolloutPool(config, [model, model], num_envs=1, visible_action_history=32)
    request = raw.reset(np.array([config.seed]), np.array([[0, 1]]))
    prefix = []
    rng = np.random.default_rng(config.seed)
    for _ in range(357):
        packet = scalar.model_request_numpy()
        action = int(packet["actions"]["action_id"][choose_teacher_action(packet, rng)])
        assert scalar.step_fast(action)[0]
        raw.step_public_policy(np.array([action], dtype=np.int32), request["state_id"], request)
        prefix.append(action)
    root = _ReplayPosition(0, config.seed, 0, len(prefix), _position_fingerprint(request, 0))
    # A deliberately different source label must not supervise the leaf.
    example = EncodedValuePosition(np.zeros(16, dtype=np.float32), 0, -1.0, (config.seed, 0), "late")

    def exact_hypotheses(search, request, rows, count, *args):
        # Exact hidden tokens are a controlled fixture, never a production
        # sampler. The actual native tree still executes the branch.
        completed = search.pool.legacy_step_snapshot(request["state_id"], request)
        return np.repeat(completed[rows, None], count, axis=1)

    monkeypatch.setattr(RoutedPoolSearch, "_actor_particles", exact_hypotheses)
    evaluate = RoutedPoolSearch._evaluate_search_wave

    def force_final_move(search, request, leaves, count, scale):
        if not search._capture_root_candidates:
            return evaluate(search, request, leaves, count, scale)
        selected = leaves["action_id"][:count] == 6259
        assert selected.any()
        search.leaf_observer(leaves, np.arange(count), None, None, None, True)
        search.pool.expand_and_backup(
            leaves["leaf_id"][:count], np.where(selected, 0, -np.inf).astype(np.float32),
            np.zeros(count, dtype=np.float32),
        )

    monkeypatch.setattr(RoutedPoolSearch, "_evaluate_search_wave", force_final_move)
    examples, summary = collect_mcts_leaf_value_positions(
        model, model, config, mcts, [(example, root, prefix)], num_envs=1, num_threads=1,
        visible_action_history=32, max_pending_leaves=1, repeats=3, rollout_temperature=0.25,
    )
    assert summary["matched_leaves"] == 1
    if target is None:
        assert not examples
        assert summary["terminal_rollouts"] == 0
        assert summary["truncated_rollouts"] == 3
    else:
        assert len(examples) == 1
        assert examples[0].return_target == target
        assert examples[0].game_key[:4] == (config.seed, 0, len(prefix), 6259)
        assert summary["terminal_rollouts"] == summary["leaf_side_wins"] == 3
