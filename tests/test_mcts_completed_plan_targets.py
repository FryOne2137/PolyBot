from types import SimpleNamespace

import numpy as np
import pytest
import torch

from polybot.config import MCTSConfig, TrainingConfig
from polybot.training import mcts_policy_pairs as policy
from polybot.training.turn_plan_policy import TurnPlanPolicyTarget


_ACTIONS = np.array([11, 21], dtype=np.int32)
_OBSERVED = np.zeros((2, 24), dtype=np.int32)
_PARTICLES = np.stack([_OBSERVED + 1, _OBSERVED + 2])
_TRACES = (((11, 31, 51), (21, 41, 61, 71)), ((11, 32, 52), (21, 42, 62, 72)))
_CONTEXT = {"game_index": 0, "map_seed": 91, "seat": 1, "move": 8}
_REQUEST = {"action_id": _ACTIONS[None, :], "action_mask": np.ones((1, 2), bool),
            "map_tokens": _OBSERVED[None, :]}


class _DetachedWorld:
    def __init__(self, particle, terminal, leaf_player):
        self.traces = dict(zip(_ACTIONS, _TRACES[particle - 1], strict=True))
        self.particle = particle
        self.terminal = terminal
        self.leaf_player = leaf_player
        self.actions = []

    def current_player(self):
        return self.leaf_player if self.actions else 1

    def is_done(self):
        return bool(self.terminal and self.actions and len(self.actions) == len(self.traces[self.actions[0]]))

    def legal_action_ids_fast(self):
        if not self.actions:
            return _ACTIONS
        trace = self.traces[self.actions[0]]
        action = trace[len(self.actions)] if len(self.actions) < len(trace) else 99
        return np.array([action], dtype=np.int32)

    def model_request_numpy(self):
        tiles = _OBSERVED.copy()
        tiles[0, :3] = self.actions[0], len(self.actions), self.particle
        return {"map_tokens": tiles, "actions": {"action_id": self.legal_action_ids_fast()}, "obs": {}}

    def step_fast(self, action):
        if action not in self.legal_action_ids_fast():
            return False, False, 0.0, -1, None
        self.actions.append(action)
        winner = int(self.actions[0] == 11) if self.is_done() else -1
        return True, self.is_done(), 0.0, winner, None


class _Source:
    def __init__(self, terminal=False, frozen=False, leaf_player=0):
        self.terminal = terminal
        self.frozen = frozen
        self.leaf_player = leaf_player

    def clone(self):
        return _Source(self.terminal, frozen=True, leaf_player=self.leaf_player)

    def current_player(self):
        return 1

    def model_request_numpy(self):
        return {"map_tokens": _OBSERVED, "actions": {"action_id": _ACTIONS}, "obs": {}}

    def make_belief_env(self, tokens, *, perspective):
        assert self.frozen and perspective == 1
        return _DetachedWorld(int(tokens[0, 0]), self.terminal, self.leaf_player)


def _settings():
    return SimpleNamespace(
        positions_per_game=1, hypotheses=2, rollout_repeats=3, rollout_max_actions=12,
        rollout_temperature=0.5, minimum_paired_repeats=3, completed_plan_targets=True,
    )


def _stub_public_inputs(monkeypatch, *, terminal=False, leaf_player=0):
    source = _Source(terminal, leaf_player=leaf_player)
    monkeypatch.setattr(policy._PairCollector, "_source", lambda *_: source)
    monkeypatch.setattr(policy, "native_global_features", lambda *_: [[]])
    monkeypatch.setattr(policy, "global_features_from_obs", lambda *_: [])

    def encode_target(model, training, request, row, action, *, comparison_action_id):
        assert request is _REQUEST and row == 0
        assert (comparison_action_id, action) == (11, 21)
        return TurnPlanPolicyTarget(torch.zeros(2, 4), torch.tensor([0.75, 0.25]), 1, comparison_index=0)

    monkeypatch.setattr(policy, "encode_policy_target", encode_target)


@pytest.mark.parametrize("leaf_player", [0, 1])
def test_mcts_collection_starts_paired_continuations_after_exact_plans(monkeypatch, leaf_player):
    _stub_public_inputs(monkeypatch, leaf_player=leaf_player)
    models = torch.nn.Linear(4, 1), torch.nn.Linear(4, 1)

    def play(*args, **kwargs):
        assert kwargs["capture_verified_plan_traces"]
        kwargs["belief_comparison_callback"](_CONTEXT, _REQUEST, 0, 11, 21, _PARTICLES, plan_traces=_TRACES)
        return {"valid": True, "completed_games": 2}

    def rollout(actors, jobs, **kwargs):
        assert actors == models and kwargs["match_max_moves"] == 16
        assert len(jobs) == 12
        expected = [((91, 0, 1, 8, hypothesis), branch, repeat)
                    for hypothesis in range(2) for repeat in range(3) for branch in range(2)]
        assert [(key, branch, repeat) for key, branch, repeat, _ in jobs] == expected
        for key, branch, _, leaf in jobs:
            trace = _TRACES[key[-1]][branch]
            rebuilt = leaf.make_world()
            assert leaf.world is not rebuilt and leaf.actions_taken == len(trace)
            assert tuple(leaf.world.actions) == tuple(rebuilt.actions) == trace
            assert rebuilt.current_player() == leaf_player and leaf.terminal is None
        # A missing opponent continuation excludes its paired outcome from
        # both value labels, even if the other branch won that repeat.
        scores = ((-1, 1), (1, None), (-1, 0))
        return {(key, branch, repeat): scores[repeat][branch] for key, branch, repeat, _ in jobs}

    def forward(map_tokens, *args, **kwargs):
        assert not kwargs["include_belief"]
        return SimpleNamespace(state=map_tokens[:, 0, :3].float())

    monkeypatch.setattr(policy, "evaluate_matches_pool", play)
    monkeypatch.setattr(policy, "_rollout_values", rollout)
    monkeypatch.setattr(models[0], "forward", forward)
    examples, report = policy.collect_mcts_policy_pairs(
        *models, TrainingConfig(max_moves=16), MCTSConfig(simulations=64, particles=2), [91],
        settings=_settings(), pool_options={"max_envs": 2, "verified_turn_reply": object()},
        auxiliary_out=[],
    )
    example, = examples
    assert example.preference == 1.0 and example.comparison_index == 0
    assert report["mcts_preferred"] == 1 and report["target_map_seeds"] == [91]
    assert report["target_source"] == "completed_turn_plans" and report["paired_plan_value_worlds"] == 2
    assert example.value_features.tolist() == [[[11, 3, 1], [21, 4, 1]], [[11, 3, 2], [21, 4, 2]]]
    sign = 1 if leaf_player == 1 else -1
    assert example.value_targets.tolist() == [[-1.0 * sign, 0.5 * sign]] * 2


@pytest.mark.parametrize("traces", [
    None,
    (_TRACES[0],),
    (_TRACES[0], ((21, 42, 62, 72), _TRACES[1][1])),
    (_TRACES[0], ((11, 31, 52), _TRACES[1][1])),
])
def test_mcts_collection_does_not_replace_missing_or_invalid_plan_with_first_action(monkeypatch, traces):
    _stub_public_inputs(monkeypatch)
    collector = policy._PairCollector(None, TrainingConfig(max_moves=16), [91], 0, _settings(), 0,
                                      require_all_hypotheses=True)
    collector.capture(_CONTEXT, _REQUEST, 0, 11, 21, _PARTICLES, plan_traces=traces)
    assert not collector.pairs


@pytest.mark.parametrize("max_moves", [11, 12])
def test_mcts_collection_keeps_root_perspective_and_excludes_terminal_after_move_cap(monkeypatch, max_moves):
    _stub_public_inputs(monkeypatch, terminal=True)
    collector = policy._PairCollector(None, TrainingConfig(max_moves=max_moves), [91], 0, _settings(), 0,
                                      require_all_hypotheses=True)
    collector.capture(_CONTEXT, _REQUEST, 0, 11, 21, _PARTICLES, plan_traces=_TRACES)
    if max_moves == 11:
        assert not collector.pairs
    else:
        pair, = collector.pairs
        assert [tuple(leaf.terminal for leaf in branches) for branches in pair.hypotheses] == [(1, -1), (1, -1)]
