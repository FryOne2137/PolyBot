import numpy as np
import torch

from polybot.config import ModelConfig
from polybot.models.policy_value_belief import PolicyValueBeliefNet
from polybot.planning.belief_movement import repair_extra_movement


def test_native_movement_repair_on_reported_seed_preserves_public_action_order():
    from PolyEnv import GameEnv

    seed = 1827452149
    source = GameEnv(seed=seed, players=(3, 2), map_size=11, map_type="lakes")
    model = PolicyValueBeliefNet(ModelConfig(d_model=16, transformer_layers=1, attention_heads=2))
    # Reconstruct the reported movement geometry with a rider on tile 25
    # and a hidden Warrior stopping its route through tile 35. This is a
    # controlled position on the reported seed, independent of model weights.
    initial = source.player_map_numpy(1).copy()
    initial[initial[:, 0] == 0] = [0, 0, -1, -1, -1, -1, -1, 0, 0, -1, -1, -1,
                                    -1, -1, 0, -1, -1, -1, 0, 2, 0, -1, -1, -1]
    initial[58, [6, 9, 10, 11, 12, 13, 14, 15, 16, 17, 20, 23]] = [0, 1, 1, 0, 0, 1, 2, 0, 0, 0, 3, -1]
    initial[25, [2, 3, 4, 5, 21, 22]] = [10, 0, 4, -1, 10, -1]
    initial[23, [2, 3, 4, 5, 21, 22]] = [10, 1, 1, -1, 10, -1]
    live = source.make_belief_env(initial, perspective=1)
    observed = live.model_request_numpy()["map_tokens"]
    assert live.current_player() == 0 and observed[23, 0] == 0

    worlds = model.conservative_completed_map_batch(
        torch.from_numpy(observed)[None], perspective_players=torch.tensor([0]), known_city_counts=torch.tensor([1]),
    ).numpy()
    public = live.legal_action_ids_fast()
    optimistic = live.make_belief_env(worlds[0], perspective=0)
    incorrect = optimistic.legal_action_ids_fast()
    extras = np.setdiff1d(incorrect, public)
    np.testing.assert_array_equal(extras, [3085, 3096])
    assert 3086 in public and not np.setdiff1d(public, incorrect).size
    np.testing.assert_array_equal(optimistic.model_request_numpy()["map_tokens"], observed)

    class NativeAcceptance:
        def belief_acceptance_mask(self, state_ids, maps):
            assert state_ids.tolist() == [1]
            hypothesis = live.make_belief_env(maps[0], perspective=0)
            return np.array([not hypothesis.is_done() and np.array_equal(hypothesis.legal_action_ids_fast(), public)])

    request = {"state_id": np.array([1]), "to_play": np.array([0]), "map_tokens": observed[None]}
    diagnostics = [{
        "env_id": 0, "reason": "legal_action_mismatch", "missing_actions": [],
        "extra_actions": [optimistic.decode_action(int(action)) for action in extras],
    }]
    original = worlds.copy()
    repaired, trials = repair_extra_movement(NativeAcceptance(), request, worlds, diagnostics)
    assert repaired.tolist() == [True] and 0 < trials <= 24
    assert np.count_nonzero(np.any(worlds != original, axis=2)) == 1
    fixed = live.make_belief_env(worlds[0], perspective=0)
    np.testing.assert_array_equal(fixed.legal_action_ids_fast(), public)
    np.testing.assert_array_equal(fixed.model_request_numpy()["map_tokens"], observed)
