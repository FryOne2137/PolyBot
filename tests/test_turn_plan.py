from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from polybot.planning.turn_plan import TurnPlanConfig, TurnPlanSearch, public_signature


class _World:
    """Two own actions and one reply, with the second own action deciding value."""

    def __init__(self, changed_observation=False):
        self.trace = []
        self.changed_observation = changed_observation

    def clone(self):
        return deepcopy(self)

    def current_player(self):
        return int(len(self.trace) == 2)

    def legal_action_ids_fast(self):
        return np.asarray([10, 20], dtype=np.int32)

    def model_request_numpy(self):
        tiles = np.zeros((4, 24), dtype=np.int32)
        if self.changed_observation and self.trace:
            tiles[0, 0] = 1
        return {
            "map_tokens": tiles,
            "obs": {"current_player": self.current_player(), "map_size": 2, "turn": 1},
            "actions": {
                "action_id": self.legal_action_ids_fast(),
                "type_id": np.asarray([0, 0]),
            },
        }

    def step_fast(self, action):
        self.trace.append(action)
        return True, False, 0, -1, {}

    def value(self):
        return 0.6 if self.trace[1:2] == [20] else -0.6


class _ThirdTurnWorld(_World):
    def current_player(self):
        return int(len(self.trace) == 2 or len(self.trace) >= 5)

    def value(self):
        if len(self.trace) < 5:
            return 0.0
        return -0.8 if self.trace[1] == 20 else 0.8


def _planner(monkeypatch, *, confirmation_changes=False, max_actions=3, world_type=_World, **config):
    search = TurnPlanSearch(
        object(), object(), torch.device("cpu"),
        TurnPlanConfig(candidates=3, confirm_particles=1, max_actions=max_actions, tactical_only=False, **config),
        visible_action_history=0,
    )

    def hypotheses(_env, _packet, _tensors, _logits, _player, _seed, metrics):
        metrics["accepted_particles"] += 1
        yield np.array([0]), world_type()
        metrics["accepted_particles"] += 1
        yield np.array([confirmation_changes]), world_type(confirmation_changes)

    def forward(_model, worlds, **_kwargs):
        output = SimpleNamespace(
            policy_logits=torch.tensor([[2.0, 0.0] for _ in worlds]),
            value=torch.tensor([world.value() for world in worlds]),
            state=torch.tensor([[world.value()] for world in worlds]),
            belief_logits=[],
        )
        tensors = SimpleNamespace(action_mask=torch.ones_like(output.policy_logits, dtype=torch.bool))
        return [world.model_request_numpy() for world in worlds], tensors, output

    monkeypatch.setattr(search, "_hypotheses", hypotheses)
    monkeypatch.setattr(search, "_world", lambda _env, tokens, *_args: world_type(bool(tokens[0])))
    monkeypatch.setattr(search, "_forward", forward)
    monkeypatch.setattr(search, "_sample", lambda *_args: 1)
    return search


def test_full_turn_can_improve_the_raw_plan_after_the_same_first_move(monkeypatch):
    root = _World()
    search = _planner(monkeypatch)
    decision = search.decide(root, raw_action=10, seed=7, capture_pair=True)
    assert decision.reason == "plan_selected"
    assert decision.actions == (10, 20)
    assert len(decision.observations) == 2
    assert decision.observations[0] == public_signature(root.model_request_numpy())
    assert decision.metrics["compared_particles"] == 2
    assert decision.metrics["simulated_actions"] == 15
    assert decision.pair is not None
    assert np.allclose(decision.pair.raw.features, [-0.6])
    assert np.allclose(decision.pair.alternative.features, [0.6])
    assert decision.pair.alternative.make_world().trace == [10, 20, 10]
    assert decision.pair.followup is None
    assert root.trace == []


def test_confirmation_falls_back_to_greedy_after_new_observation(monkeypatch):
    search = _planner(monkeypatch, confirmation_changes=True)
    decision = search.decide(_World(), raw_action=10, seed=7, capture_pair=True)
    assert decision.reason == "confirmation_rejected"
    assert decision.actions == ()
    assert decision.pair is not None


def test_tied_hypothesis_can_confirm_with_gain_on_a_separate_world(monkeypatch):
    search = _planner(monkeypatch)
    search.config = replace(search.config, confirm_particles=2)

    def hypotheses(*args):
        for index in range(3):
            yield np.array([index]), _World(index == 1)

    monkeypatch.setattr(search, "_hypotheses", hypotheses)
    monkeypatch.setattr(search, "_world", lambda _env, tokens, *_args: _World(tokens[0] == 1))
    decision = search.decide(_World(), raw_action=10, seed=7)
    assert decision.reason == "plan_selected"
    assert decision.metrics["compared_particles"] == 3


def test_budget_cutoff_does_not_score_unfinished_reply(monkeypatch):
    search = _planner(monkeypatch, max_actions=2)
    decision = search.decide(_World(), raw_action=10, seed=7, capture_pair=True)
    assert decision.reason == "no_comparable_plan"
    assert decision.pair is None
    assert decision.metrics["unfinished_branches"] == 3
    assert decision.metrics["simulated_actions"] == 6


@pytest.mark.parametrize("root_player", [0, 1])
def test_third_turn_flips_opponent_value_and_preserves_captured_leaves(monkeypatch, root_player):
    class World(_ThirdTurnWorld):
        def current_player(self):
            return super().current_player() ^ root_player

    search = _planner(monkeypatch, world_type=World, third_turn_max_actions=2)
    root = World()
    decision = search.decide(root, raw_action=10, seed=7, capture_pair=True)
    assert decision.reason == "plan_selected"
    assert decision.actions == (10, 20)
    assert len(decision.observations) == 2
    assert decision.metrics["third_turn_simulated_actions"] == 8
    assert decision.metrics["third_turn_complete_pairs"] == 2
    assert decision.metrics["third_turn_decisions_changed"] == 1
    assert decision.pair is not None
    assert decision.pair.raw.world.trace == [10, 10, 10]
    assert decision.pair.alternative.world.trace == [10, 20, 10]
    assert decision.pair.alternative.make_world().trace == [10, 20, 10]
    followup = decision.pair.followup
    assert followup is not None and followup.player == decision.pair.player == root_player
    assert followup.turn == decision.pair.turn
    for leaf, trace, value in (
        (followup.raw, [10, 10, 10, 10, 10], 0.8),
        (followup.alternative, [10, 20, 10, 10, 10], -0.8),
    ):
        assert leaf.world.current_player() != root_player
        assert leaf.actions_taken == 5
        assert leaf.world.trace == leaf.make_world().trace == trace
        assert leaf.features == pytest.approx([value])
    assert root.trace == []


@pytest.mark.parametrize("timeout_at_confirmation", [False, True])
def test_incomplete_third_turn_preserves_two_turn_decision(monkeypatch, timeout_at_confirmation):
    class World(_ThirdTurnWorld):
        def current_player(self):
            # Keep just the alternative in the second own turn one step longer.
            late = self.trace[1:2] == [20] and (not timeout_at_confirmation or self.changed_observation)
            return int(len(self.trace) == 2 or len(self.trace) >= 4 + late)

        def model_request_numpy(self):
            packet = super().model_request_numpy()
            packet["map_tokens"][0, 0] = 0
            return packet

        def value(self):
            if len(self.trace) >= 4:
                return -0.8 if self.trace[1] == 20 else 0.0
            return 0.3 if len(self.trace) == 3 and self.trace[1] == 20 else 0.0

    search = _planner(monkeypatch, world_type=World, third_turn_max_actions=1, confirmation_changes=True)
    decision = search.decide(World(), raw_action=10, seed=7)
    assert decision.actions == (10, 20)
    assert decision.metrics["third_turn_incomplete_pairs"] == 1
    assert decision.metrics["third_turn_complete_pairs"] == int(timeout_at_confirmation)
    assert decision.metrics["third_turn_decisions_changed"] == 0


def test_third_turn_cutoff_leaves_only_the_complete_two_turn_pair(monkeypatch):
    search = _planner(monkeypatch, world_type=_ThirdTurnWorld, third_turn_max_actions=1)
    decision = search.decide(_ThirdTurnWorld(), raw_action=10, seed=7, capture_pair=True)
    assert decision.metrics["third_turn_incomplete_pairs"] == 1
    assert decision.pair is not None
    assert decision.pair.alternative.world.trace == [10, 20, 10]
    assert decision.pair.followup is None


def test_diagnostic_preserves_actual_third_turn_veto(monkeypatch):
    class VetoWorld(_ThirdTurnWorld):
        def model_request_numpy(self):
            packet = super().model_request_numpy()
            # Keep the planned observation consistent across the mock particles.
            packet["map_tokens"][0, 0] = 0
            return packet

        def value(self):
            if len(self.trace) >= 5:
                # Positive is good for the opponent at this leaf.
                return 0.8 if self.trace[1] == 20 else -0.8
            return 0.4 if self.trace[1:2] == [20] else 0.0

    root = VetoWorld()
    search = _planner(monkeypatch, world_type=VetoWorld, third_turn_max_actions=2, confirmation_changes=True)
    decision = search.decide(root, raw_action=10, seed=7, diagnostic_margin=0.02, diagnostic_third_turn_max_actions=1)
    assert decision.metrics["third_turn_decisions_changed"] == 1
    assert decision.actions == ()
    assert decision.pair is None
    diagnostic = decision.diagnostic
    assert diagnostic is not None
    assert diagnostic.kind == "third_turn_veto"
    assert diagnostic.reason == decision.reason
    first, confirmation = diagnostic.hypotheses
    assert first.two_turn_gain == pytest.approx(0.1)
    assert first.third_turn_gain == pytest.approx(-0.4)
    assert not first.third_turn_shadow
    assert confirmation.two_turn_gain == pytest.approx(0.1)
    assert confirmation.third_turn_scores is None
    assert confirmation.hypothesis_id != first.hypothesis_id
    assert diagnostic.pair.raw.make_world().trace == [10, 10, 10]
    assert diagnostic.pair.alternative.make_world().trace == [10, 20, 10]
    assert diagnostic.raw_actions == (10, 10)
    assert diagnostic.alternative_actions == (10, 20)
    assert root.trace == []


def test_diagnostic_shadows_third_turn_without_changing_training_decision(monkeypatch):
    class NearThresholdWorld(_ThirdTurnWorld):
        def value(self):
            if len(self.trace) >= 5:
                return super().value()
            return 0.16 if self.trace[1:2] == [20] else 0.0

    root = NearThresholdWorld()
    search = _planner(monkeypatch, world_type=NearThresholdWorld)
    baseline = search.decide(root, raw_action=10, seed=7, capture_pair=True)
    audited = search.decide(root, raw_action=10, seed=7, capture_pair=True,
                            diagnostic_margin=0.02, diagnostic_third_turn_max_actions=2)
    assert audited.actions == baseline.actions == ()
    assert audited.reason == baseline.reason == "raw_preferred"
    assert audited.metrics == baseline.metrics
    assert baseline.diagnostic is None
    diagnostic = audited.diagnostic
    assert diagnostic is not None
    assert diagnostic.kind == "below_threshold"
    assert diagnostic.pair is audited.pair
    first, = diagnostic.hypotheses
    assert first.two_turn_gain == pytest.approx(0.04)
    assert first.third_turn_gain == pytest.approx(0.4)
    assert first.third_turn_shadow
    assert audited.pair.alternative.world.trace == [10, 20, 10]
    assert root.trace == []


def test_public_signature_guards_observations_and_legal_actions():
    before = _World().model_request_numpy()
    after = deepcopy(before)
    after["map_tokens"][0, 6] = 54
    assert public_signature(before) == public_signature(after)
    after["map_tokens"][0, 0] = 1
    assert public_signature(before) != public_signature(after)
    after = deepcopy(before)
    after["actions"]["action_id"][0] = 8
    assert public_signature(before) != public_signature(after)


@pytest.mark.parametrize("scale", [-0.1, float("nan")])
def test_turn_plan_rejects_invalid_value_scale(scale):
    with pytest.raises(ValueError, match="value scale"):
        TurnPlanConfig(value_scale=scale)
