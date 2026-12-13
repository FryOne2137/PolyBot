from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from polybot.training import turn_plan_value as value
from polybot.training.flat_experiments import FlatImprovements
from polybot.training.flat_value import EncodedValuePosition


def _examples(seed):
    key = seed, 0, 0, 10
    return [EncodedValuePosition(np.asarray([target, 0], np.float32), 3, target, key, "opening")
            for target in (-1.0, 1.0)]


def test_replay_preserves_paired_rows_and_map_reservations(tmp_path):
    path = tmp_path / "replay.npz"
    identity = {"feature_width": 2, "encoder": "test"}
    value.save_turn_plan_replay(path, _examples(11), identity=identity, reserved_map_seeds=(101,))
    value.save_turn_plan_replay(path, [], identity=identity, attempted_map_seeds=(12,))
    assert [row.game_key[0] for row in value.load_turn_plan_replay(path, identity=identity)] == [11, 11]
    value.save_turn_plan_replay(path, _examples(13), identity=identity, capacity=2)
    actual = value.load_turn_plan_replay(path, identity=identity)
    assert [row.game_key[0] for row in actual] == [13, 13]
    np.testing.assert_array_equal(actual[1].features, [1, 0])
    assert value.turn_plan_replay_maps(path, identity=identity) == ({11, 12, 13}, {101})
    with pytest.raises(ValueError, match="held-out"):
        value.save_turn_plan_replay(path, _examples(101), identity=identity)
    with pytest.raises(ValueError, match="reserved"):
        value.load_turn_plan_replay(path, identity=identity, reserved_map_seeds=(11,))
    with pytest.raises(ValueError, match="identity"):
        value.load_turn_plan_replay(path, identity={**identity, "encoder": "different"})
    assert len(value.load_turn_plan_replay(path, identity=identity)) == 2


class _Candidate(nn.Module):
    def __init__(self):
        super().__init__()
        self.value_head = nn.Sequential(nn.Linear(2, 1, bias=False), nn.Tanh())
        nn.init.zeros_(self.value_head[0].weight)
        self.policy = nn.Linear(2, 2)
        self.config = SimpleNamespace(d_model=2)


def test_fit_selects_preference_gain_and_restores_original_weights():
    candidate = _Candidate()
    replay = _examples(11) + _examples(12)
    selection = _examples(101) + _examples(102)
    settings = FlatImprovements(value_updates=4, value_batch_size=4, value_learning_rate=0.1)
    before = {name: tensor.detach().clone() for name, tensor in candidate.state_dict().items()}
    head, report = value.fit_turn_plan_value(candidate, replay, selection, settings, seed=13,
                                             minimum_informative_pairs=2)
    assert head is not None
    assert report["selected_updates"] > 0
    assert report["before"]["preference_accuracy"] == 0
    assert report["after"]["preference_accuracy"] == 1
    assert candidate.training
    assert all(torch.equal(tensor, before[name]) for name, tensor in candidate.state_dict().items())
    with pytest.raises(ValueError, match="disjoint"):
        value.fit_turn_plan_value(candidate, replay, replay, settings, seed=13, minimum_informative_pairs=2)


def test_label_uses_only_complete_repeats_and_preserves_acting_perspective(monkeypatch):
    candidate = _Candidate()
    context = {"map_seed": 11, "game_index": 0, "seat": 1, "moves": 8}
    key = 11, 0, 1, 8
    world = SimpleNamespace(is_done=lambda: False, current_player=lambda: 1)
    raw = SimpleNamespace(world=world, features=np.array([0, 3]), terminal=None)
    alternative = SimpleNamespace(world=world, features=np.array([1, 3]), terminal=None)
    pair = SimpleNamespace(raw=raw, alternative=alternative, player=1, turn=8)

    def outcomes(models, jobs, **kwargs):
        assert [(job[0], job[1], job[2]) for job in jobs] == [
            (key, branch, repeat) for repeat in range(3) for branch in range(2)
        ]
        assert all(not model.training for model in models)
        return {(key, 0, 0): -1, (key, 1, 0): 1, (key, 0, 1): 1, (key, 0, 2): -1, (key, 1, 2): 0}

    monkeypatch.setattr(value, "_rollout_values", outcomes)
    examples, report = value.label_turn_plan_pairs(
        candidate, candidate, [(context, pair)], SimpleNamespace(seed=14, max_moves=1600),
        visible_action_history=32, repeats=3,
    )
    assert report["completed_rollout_pairs"] == 2
    assert report["informative_pairs"] == 1
    assert report["rollouts"][0]["terminal_scores"][1] == [1, None]
    assert [row.game_key for row in examples] == [key, key]
    assert [row.return_target for row in examples] == [-1, 0.5]
    assert all(row.to_root_sign == 1 for row in examples)
    assert candidate.training


def test_alternate_branches_share_random_streams_even_across_inference_batches(monkeypatch):
    class World:
        def current_player(self):
            return 1

        def model_request_numpy(self):
            return {"actions": {"action_id": [0, 1]}}

        def step_fast(self, action):
            return True, True, 0.0, action, 1

    class Policy(_Candidate):
        def forward(self, *args, **kwargs):
            return SimpleNamespace(policy_logits=torch.zeros_like(args[4], dtype=torch.float32))

    def pack(packets, device, events):
        inf = torch.zeros(len(packets), 2)
        return SimpleNamespace(map_tokens=inf, global_features=inf, action_categorical=inf,
                               action_continuous=inf, event_features=inf, action_mask=inf == 0)

    monkeypatch.setattr(value, "packets_to_tensors", pack)
    monkeypatch.setattr(value, "belief_world_events", lambda *args: {})
    monkeypatch.setattr(value, "_validate_rebuilt_leaf", lambda *args: None)
    learner = Policy()
    leaf = SimpleNamespace(make_world=World, source_events={})
    key = 11, 0, 1, 8
    jobs = [(key, branch, repeat, leaf) for repeat in range(12) for branch in range(2)]
    results = value._rollout_values((learner, learner), jobs, seed=2137, history=0, temperature=1.0,
                                    max_actions=1, batch_size=3)
    assert all(results[key, 0, repeat] == results[key, 1, repeat] for repeat in range(12))
    assert {results[key, 0, repeat] for repeat in range(12)} == {-1, 1}
    capped = SimpleNamespace(make_world=World, source_events={}, actions_taken=2)
    results = value._rollout_values((learner, learner), [(key, 0, 0, leaf), (key, 1, 0, capped)],
                                    seed=2137, history=0, temperature=1.0, max_actions=10,
                                    batch_size=3, match_max_moves=10)
    assert set(results) == {(key, 0, 0)}
