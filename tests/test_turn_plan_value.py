from dataclasses import replace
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


def test_third_turn_replay_stores_local_targets_in_a_separate_identity(tmp_path):
    original = tmp_path / "two-turn.npz"
    followup = tmp_path / "three-turn.npz"
    identity = {"feature_width": 2, "feature_source": "detached_after_opponent_turn"}
    h3_identity = {**identity, "feature_source": value.THIRD_TURN_REPLAY_SOURCE}
    legacy = _examples(11)
    h3_rows = [replace(row, return_target=-row.return_target, to_root_sign=-1) for row in _examples(11)]

    value.save_turn_plan_replay(original, legacy, identity=identity)
    old_bytes = original.read_bytes()
    value.save_turn_plan_replay(followup, h3_rows, identity=h3_identity, reserved_map_seeds=(101,))
    restored = value.load_turn_plan_replay(followup, identity=h3_identity)
    assert [row.to_root_sign for row in restored] == [-1, -1]
    assert [row.return_target for row in restored] == [1, -1]
    assert value.turn_plan_replay_maps(followup, identity=h3_identity) == ({11}, {101})
    with pytest.raises(ValueError, match="identity"):
        value.load_turn_plan_replay(followup, identity=identity)
    with pytest.raises(ValueError, match="malformed"):
        value.save_turn_plan_replay(followup, legacy, identity=h3_identity)
    with pytest.raises(ValueError, match="malformed"):
        value.save_turn_plan_replay(original, h3_rows, identity=identity)
    assert original.read_bytes() == old_bytes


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


@pytest.mark.parametrize("horizon, other_seat, expected_sign", [(2, 1, 1), (3, 0, -1)])
def test_label_uses_only_complete_repeats_and_preserves_acting_perspective(monkeypatch, horizon, other_seat, expected_sign):
    candidate = _Candidate()
    context = {"map_seed": 11, "game_index": 0, "seat": 1, "moves": 8}
    key = 11, 0, 1, 8
    world = SimpleNamespace(is_done=lambda: False, current_player=lambda: other_seat)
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
        visible_action_history=32, repeats=3, horizon=horizon,
    )
    assert report["completed_rollout_pairs"] == 2
    assert report["informative_pairs"] == 1
    assert report["rollouts"][0]["terminal_scores"][1] == [1, None]
    assert report["rollouts"][0]["paired_targets"] == [-1, 0.5]
    assert report["terminal_scores_perspective"] == "root_seat"
    assert [row.game_key for row in examples] == [key, key]
    assert [row.return_target for row in examples] == [-expected_sign, 0.5 * expected_sign]
    assert all(row.to_root_sign == expected_sign for row in examples)
    assert candidate.training
    with pytest.raises(ValueError, match="expected acting seat"):
        value.label_turn_plan_pairs(
            candidate, candidate, [(context, pair)], SimpleNamespace(seed=14, max_moves=1600),
            visible_action_history=32, horizon=5 - horizon,
        )


def test_third_turn_continuations_start_on_the_opponents_policy(monkeypatch):
    class World:
        def current_player(self):
            return 0

        def is_done(self):
            return False

        def model_request_numpy(self):
            return {"map_tokens": np.zeros((1, 2)), "actions": {"action_id": [0, 1]}}

        def step_fast(self, action):
            return True, True, 0.0, action, 1

    class Policy(_Candidate):
        def __init__(self, logits):
            super().__init__()
            self.logits = torch.tensor(logits, dtype=torch.float32)
            self.calls = 0

        def forward(self, *args, **kwargs):
            self.calls += 1
            return SimpleNamespace(policy_logits=self.logits.expand(len(args[4]), -1))

    def pack(packets, device, events):
        inf = torch.zeros(len(packets), 2)
        return SimpleNamespace(map_tokens=inf, global_features=inf, action_categorical=inf,
                               action_continuous=inf, event_features=inf, action_mask=inf == 0)

    monkeypatch.setattr(value, "packets_to_tensors", pack)
    monkeypatch.setattr(value, "belief_world_events", lambda *args: {})
    root = Policy([0, 1])
    enemy = Policy([1, 0])
    leaf = SimpleNamespace(world=World(), make_world=World, source_events={}, features=np.zeros(2), terminal=None)
    context = {"map_seed": 11, "game_index": 0, "seat": 1, "moves": 8}
    pair = SimpleNamespace(raw=leaf, alternative=leaf, player=1, turn=8)
    examples, report = value.label_turn_plan_pairs(
        root, enemy, [(context, pair)], SimpleNamespace(seed=14, max_moves=1600),
        visible_action_history=0, repeats=1, horizon=3, temperature=0,
    )
    assert root.calls == 0 and enemy.calls == 1
    assert [row.return_target for row in examples] == [1, 1]
    assert report["rollouts"][0]["terminal_scores"] == [[-1, -1]]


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


def test_refilling_continuations_keeps_outcomes_and_reduces_policy_calls(monkeypatch):
    class World:
        def __init__(self, length, player):
            self.remaining = length
            self.player = player

        def current_player(self):
            return self.player

        def model_request_numpy(self):
            return {"actions": {"action_id": [0, 1]}}

        def step_fast(self, action):
            self.remaining -= 1
            self.player = 1 - self.player
            return True, self.remaining == 0, 0.0, action, 1

    class Policy(_Candidate):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def forward(self, *args, **kwargs):
            self.calls += 1
            return SimpleNamespace(policy_logits=torch.zeros_like(args[4], dtype=torch.float32))

    def pack(packets, device, events):
        data = torch.zeros(len(packets), 2)
        return SimpleNamespace(map_tokens=data, global_features=data, action_categorical=data,
                               action_continuous=data, event_features=data, action_mask=data == 0)

    monkeypatch.setattr(value, "packets_to_tensors", pack)
    monkeypatch.setattr(value, "belief_world_events", lambda *args: {})
    monkeypatch.setattr(value, "_validate_rebuilt_leaf", lambda *args: None)
    model = Policy()
    jobs = []
    for index, length in enumerate([8, 2, 8, 2, 8, 2, 8, 2]):
        leaf = SimpleNamespace(make_world=lambda n=length: World(n, 1), source_events={}, actions_taken=1)
        key = 11, index, 1, 3 if index == 6 else 0
        jobs.extend((key, branch, 0, leaf) for branch in range(2))
    args = dict(seed=2137, history=0, temperature=1.0, max_actions=10, batch_size=4, match_max_moves=10)
    fixed = value._rollout_values((model, model), jobs, **args)
    fixed_calls = model.calls
    model.calls = 0
    refilled = value._rollout_values((model, model), jobs, **args, refill=True)
    assert refilled == fixed
    assert model.calls < fixed_calls
    assert len(refilled) == 14  # both branches of the capped game are excluded
    assert all(refilled[key, 0, repeat] == score for (key, _, repeat), score in refilled.items())
