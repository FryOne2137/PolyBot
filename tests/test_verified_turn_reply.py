from types import SimpleNamespace

import numpy as np
import pytest
import torch

from polybot.config import TrainingConfig
from polybot.evaluation import verified_turn_reply


_LEGAL = np.array([101, 202, 303], dtype=np.int32)


class _Branch:
    def __init__(self, particle):
        self.particle = particle
        self.actions = []

    def current_player(self):
        return (0, 0, 1, 1, 0, 0, 1)[len(self.actions)]

    def legal_action_ids_fast(self):
        return np.array([410]) if self.actions else _LEGAL

    def is_done(self):
        return False

    def step_fast(self, action):
        assert action in self.legal_action_ids_fast()
        self.actions.append(action)
        return True, False, 0.0, -1, None


@pytest.mark.parametrize(
    "reply_limit,next_limit,distinct,initial_choice,challenger_wins,agreement,expected,expected_steps,stat",
    [
        (4, 2, True, 2, True, False, 2, 6, "scored_roots"),
        (4, 2, True, 0, True, False, 2, 6, "scored_roots"),  # The native top agrees with raw.
        (4, 2, True, 2, False, False, 0, 6, "scored_roots"),  # Keep raw but retain the comparison.
        (3, 2, True, 2, True, False, 0, 3, "incomplete_reply_roots"),
        (4, 1, True, 2, True, False, 0, 5, "incomplete_next_turn_roots"),
        (4, 2, False, 2, True, False, 0, 0, "insufficient_particles"),
        (4, 0, True, 2, True, False, 2, 4, "scored_roots"),
        (4, 0, True, 2, None, False, 2, 4, "scored_roots"),
        (4, 0, True, 2, None, True, 0, 4, "particle_disagreement_roots"),
        (4, 2, True, 2, True, True, 2, 6, "scored_roots"),
    ],
)
def test_verification_requires_complete_plans_in_both_worlds(
    monkeypatch, reply_limit, next_limit, distinct, initial_choice, challenger_wins, agreement,
    expected, expected_steps, stat,
):
    observed = np.zeros((3, 24), dtype=np.int32)
    state = {
        "to_play": np.array([0]), "agent_id": np.array([0]),
        "map_tokens": observed[None], "action_id": _LEGAL[None], "action_mask": np.ones((1, 3), bool),
    }
    visits = [8, 3, 21] if initial_choice == 2 else [21, 3, 8]
    root = {**state, "visit_count": np.array([visits])}
    selected = np.array([initial_choice])
    raw_policy = np.array([[0.7, 0.2, 0.1]])
    particles = np.stack([observed, observed + int(distinct)])[None]
    branches = []

    class Source:
        def current_player(self):
            return 0

        def model_request_numpy(self):
            return {"map_tokens": observed, "actions": {"action_id": _LEGAL}, "obs": {}}

        def make_belief_env(self, tokens, *, perspective):
            assert perspective == 0
            branch = _Branch(int(tokens[0, 0]))
            branches.append(branch)
            return branch

    config = verified_turn_reply.VerifiedTurnReplyConfig(reply_limit, next_limit, 0.05, agreement)
    candidate, opponent = object(), object()
    planner = verified_turn_reply.VerifiedTurnReply(
        (candidate, opponent), torch.device("cpu"), TrainingConfig(device="cpu"), [1234], config, 32,
        value_scale=0.25, capture_plan_traces=True,
    )
    planner.sources[0] = Source()
    monkeypatch.setattr(verified_turn_reply, "native_global_features", lambda *args: np.zeros((1, 1)))
    monkeypatch.setattr(verified_turn_reply, "global_features_from_obs", lambda *args: np.zeros(1))
    forwards = []

    def forward(model, worlds, *, events):
        assert model is candidate
        turns = {len(world.actions) for world in worlds}
        assert turns in ({4}, {6})
        forwards.append(turns.pop())
        assert len(worlds) == 4
        assert [world.particle for world in worlds] == [0, 0, 1, 1]
        assert [world.actions[0] for world in worlds] == [101, 303, 101, 303]
        assert all(world.current_player() == (forwards[-1] == 6) for world in worlds)
        values = (
            [-0.6, 0.5, 0.1, 0.0] if challenger_wins is None else
            [-0.6, 0.5, -0.6, 0.5] if challenger_wins else
            [0.6, -0.5, 0.6, -0.5]
        )
        return (
            [{"actions": {"action_id": np.array([410])}} for _ in worlds],
            SimpleNamespace(action_mask=torch.ones((len(worlds), 1), dtype=torch.bool)),
            SimpleNamespace(
                # The third turn ends on the opposing observer.
                value=(1 if forwards[-1] == 4 else -1) * torch.tensor(values),
                policy_logits=torch.ones((len(worlds), 1)),
            ),
        )

    monkeypatch.setattr(planner.search, "_forward", forward)
    verified = planner.refine(state, root, np.ones(1, dtype=bool), selected, particles, raw_policy)
    assert selected.tolist() == [expected]
    assert verified.tolist() == [expected != 0] and planner.stats[stat] == 1
    has_comparison = stat in {"scored_roots", "particle_disagreement_roots"}
    assert planner.comparison_columns.tolist() == [2 if has_comparison else -1]
    assert planner.comparison_traces == (
        {0: ((tuple(branches[0].actions), tuple(branches[1].actions)),
             (tuple(branches[2].actions), tuple(branches[3].actions)))} if has_comparison else {}
    )
    assert len({id(branch) for branch in branches}) == (4 if distinct else 2)
    assert all(len(branch.actions) == expected_steps for branch in branches)
    assert planner.stats["simulated_actions"] == len(branches) * expected_steps
    planner.refine(state, root, np.zeros(1, dtype=bool), selected, particles, raw_policy)
    assert planner.comparison_columns.tolist() == [-1]
    assert planner.comparison_traces == {}


def test_planner_searches_only_candidate_turn_starts_with_a_real_choice():
    planner = verified_turn_reply.VerifiedTurnReply(
        (object(), object()), torch.device("cpu"), TrainingConfig(device="cpu"), [1, 2, 3, 4, 5],
        verified_turn_reply.VerifiedTurnReplyConfig(), 32, value_scale=0.25,
    )
    planner.previous_players[1] = 0
    request = {
        "to_play": np.array([0, 0, 1, 1, 0]), "agent_id": np.array([0, 0, 1, 0, 0]),
        "action_mask": np.array([[1, 1], [1, 1], [1, 1], [1, 0], [1, 1]], dtype=bool),
    }
    active = np.array([True, True, True, True, False])
    np.testing.assert_array_equal(planner.search_mask(request, active), [True, False, False, False, False])
