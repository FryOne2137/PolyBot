from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest
import torch

from polybot.config import ModelConfig, TrainingConfig
from polybot.models.policy_value_belief import PolicyValueBeliefNet
from polybot.training import mcts_joint_fit
from polybot.training.mcts_joint_fit import (
    fit_joint_mcts_heads,
    joint_mcts_head_state,
    load_joint_mcts_head_state,
)
from polybot.training.mcts_policy_curriculum import _policy_replay, _reserve_map_schedules
from polybot.training.replay_buffer import TrainingExample
from polybot.training.turn_plan_policy import TurnPlanPolicyTarget


def _model_and_target():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(30)
        model = PolicyValueBeliefNet(ModelConfig(
            d_model=16, transformer_layers=1, attention_heads=4, belief_decoder_layers=1,
            action_encoder_dim=16, action_encoder_heads=4, action_latent_count=4,
        ))
        actions = torch.randn(2, 16)
    with torch.no_grad():
        anchor = model.shared_action_policy(actions).squeeze(-1).softmax(dim=-1)
    return model, TurnPlanPolicyTarget(actions, anchor, 1)


def _example(*, terminal, hidden):
    observed = np.zeros((9, 24), dtype=np.int64)
    observed[:, 0] = 1
    observed[:, 19] = 2
    full_map = observed.copy()
    full_map[4, 19] = 1
    if hidden:
        observed[4, 0] = 0
        observed[4, 19] = 0
    return TrainingExample(
        map_tokens=observed, global_features=np.zeros(9, dtype=np.float32),
        event_features=np.zeros(12, dtype=np.float32), action_categorical=np.zeros((2, 12), dtype=np.int64),
        action_continuous=np.zeros((2, 4), dtype=np.float32), policy_target=np.zeros(2, dtype=np.float32),
        full_map_target=full_map, hidden_mask=observed[:, 0] == 0, player_id=0,
        value_target=1.0 if terminal else float("nan"), value_loss_weight=float(terminal),
    )


@pytest.mark.parametrize("comparison_index", [None, 0])
def test_joint_mcts_fit_updates_all_three_heads_in_one_step_and_restores_model(comparison_index):
    model, target = _model_and_target()
    if comparison_index is not None:
        target = replace(target, comparison_index=comparison_index, preference=0.1, preference_weight=0.8)
    model.train()
    model.map_transformer.eval()
    model.shared_action_policy.requires_grad_(False)
    initial = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    modes = [module.training for module in model.modules()]
    requires_grad = [parameter.requires_grad for parameter in model.parameters()]
    aux = [_example(terminal=True, hidden=False), _example(terminal=False, hidden=True)]

    proposal, report = fit_joint_mcts_heads(
        model, [target], aux, TrainingConfig(map_size=3), updates=1, batch_size=1, learning_rate=1e-3, seed=7,
    )
    assert proposal is not None
    assert report["updates"] == report["policy_updates"] == report["value_updates"] == report["belief_updates"] == 1
    assert report["terminal_value_examples"] == report["hidden_belief_examples"] == 1
    assert report["engine_action_constraint_examples"] == report["engine_action_constraint_samples"] == 0
    assert report["mean_engine_action_constraint_loss"] == 0.0
    assert report["paired_policy_examples"] == report["raw_preferred_policy_examples"] == int(comparison_index is not None)
    for role, prefix in (("policy", "shared_action_policy."), ("value", "value_head."), ("belief", "belief_")):
        assert np.isfinite(report[f"mean_{role}_loss"])
        assert any(not torch.equal(initial[name], output) for name, output in proposal.items()
                   if name.startswith(prefix))
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(tensor, initial[name], rtol=0, atol=0)
    assert [module.training for module in model.modules()] == modes
    assert [parameter.requires_grad for parameter in model.parameters()] == requires_grad

    load_joint_mcts_head_state(model, proposal)
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(tensor, proposal.get(name, initial[name]), rtol=0, atol=0)


def test_joint_mcts_requires_a_terminal_target_to_fit():
    model, target = _model_and_target()
    optimizer_state = {"untouched": True}
    proposal, report = fit_joint_mcts_heads(
        model, [target], [_example(terminal=False, hidden=True)], TrainingConfig(map_size=3),
        updates=1, batch_size=1, learning_rate=1e-3, seed=7,
        optimizer_state_out=optimizer_state,
    )
    assert proposal is None and report["updates"] == 0
    assert report["reason"] == "insufficient_joint_training_labels"
    assert optimizer_state == {"untouched": True}


def test_joint_mcts_replays_leaf_values_with_legacy_policy_targets(tmp_path):
    model, target = _model_and_target()
    legacy = replace(target, comparison_index=0)
    features = torch.arange(64, dtype=torch.float32).reshape(2, 2, 16) / 64
    outcomes = torch.tensor([[0.5, -0.75], [0.0, -0.5]])
    paired = replace(legacy, value_features=features, value_targets=outcomes)
    ledger = tmp_path / "maps.sqlite"
    split = "mcts_policy_train"
    seeds = _reserve_map_schedules(ledger, [(split, 1, 2)])[split]
    _policy_replay(ledger, "example", [legacy], seeds[:1], seeds)
    replay, maps = _policy_replay(ledger, "example", [paired], seeds[1:], seeds)
    assert maps == set(seeds)
    assert replay[0].value_features is None and replay[0].value_targets is None
    torch.testing.assert_close(replay[1].value_features, features)
    torch.testing.assert_close(replay[1].value_targets, outcomes)

    with torch.no_grad():
        values = model.value_head(features).squeeze(-1)
        expected = torch.nn.functional.smooth_l1_loss(
            values[:, 1] - values[:, 0], outcomes[:, 1] - outcomes[:, 0],
        ).item()
    proposal, report = fit_joint_mcts_heads(
        model, replay, [_example(terminal=True, hidden=True)], TrainingConfig(map_size=3),
        updates=1, batch_size=2, learning_rate=1e-3, seed=7,
    )
    assert proposal is not None
    assert report["paired_value_examples"] == 1 and report["paired_value_samples"] == 2
    assert report["mean_paired_value_gap_loss"] == pytest.approx(expected)


def test_joint_mcts_reserves_engine_constraint_rows_and_uses_their_loss(monkeypatch):
    model, target = _model_and_target()
    value = _example(terminal=True, hidden=False)
    regular = [_example(terminal=False, hidden=True) for _ in range(10)]
    focus = [replace(
        row, engine_action_constraint_priority=True, engine_action_constraint_tiles=row.hidden_mask.copy(),
        engine_action_constraint_score=3.0,
    ) for row in regular[:2]]
    stack_examples = mcts_joint_fit.stack_examples

    def check_batch(rows, device):
        assert len(rows) == len({id(row) for row in rows}) == 4
        assert any(row is value for row in rows)
        assert sum(row.engine_action_constraint_priority for row in rows) == 2
        return stack_examples(rows, device)

    monkeypatch.setattr(mcts_joint_fit, "stack_examples", check_batch)
    proposal, report = fit_joint_mcts_heads(
        model, [target], [value, *regular, *focus],
        TrainingConfig(map_size=3, engine_action_constraint_weight=1.0, engine_action_constraint_replay_fraction=0.5),
        updates=2, batch_size=4, learning_rate=1e-3, seed=7,
    )
    assert proposal is not None
    assert report["engine_action_constraint_examples"] == 2
    assert report["engine_action_constraint_samples"] == 4
    assert report["mean_engine_action_constraint_loss"] > 0
    assert np.isfinite(report["mean_engine_action_constraint_loss"])


def test_joint_mcts_zero_engine_constraint_weight_preserves_the_legacy_fit():
    model, target = _model_and_target()
    training = TrainingConfig(map_size=3, engine_action_constraint_weight=0.0)
    examples = [_example(terminal=True, hidden=True) for _ in range(4)]
    focused = replace(
        examples[0], engine_action_constraint_priority=True,
        engine_action_constraint_tiles=examples[0].hidden_mask.copy(), engine_action_constraint_score=4.0,
    )
    fit_options = dict(updates=2, batch_size=2, learning_rate=1e-3, seed=7)
    legacy, _ = fit_joint_mcts_heads(model, [target], examples, training, **fit_options)
    proposal, report = fit_joint_mcts_heads(model, [target], [focused, *examples[1:]], training, **fit_options)
    assert proposal is not None and legacy is not None
    torch.testing.assert_close(proposal, legacy, rtol=0, atol=0)
    assert report["engine_action_constraint_examples"] == 1
    assert report["engine_action_constraint_samples"] == report["mean_engine_action_constraint_loss"] == 0


def test_joint_mcts_fit_resumes_adamw_without_mutating_previous_state():
    model, target = _model_and_target()
    example = _example(terminal=True, hidden=True)
    examples = [replace(
        example, engine_action_constraint_tiles=example.hidden_mask.copy(), engine_action_constraint_score=1.0,
    )]
    training = TrainingConfig(map_size=3)
    first_optimizer = {}
    first_heads, _ = fit_joint_mcts_heads(
        model, [target], examples, training, updates=1, batch_size=1, seed=7,
        learning_rate=1e-3, optimizer_state_out=first_optimizer,
    )
    assert first_heads is not None and first_optimizer["state"]
    load_joint_mcts_head_state(model, first_heads)
    previous_optimizer = deepcopy(first_optimizer)

    next_optimizer = {}
    next_heads, report = fit_joint_mcts_heads(
        model, [target], examples, training, updates=1, batch_size=1, seed=8,
        learning_rate=5e-4, optimizer_state=first_optimizer, optimizer_state_out=next_optimizer,
    )
    assert next_heads is not None and report["updates"] == 1
    assert report["mean_engine_action_constraint_loss"] > 0
    assert first_optimizer["param_groups"][0]["lr"] == 1e-3
    assert next_optimizer["param_groups"][0]["lr"] == 5e-4
    assert first_optimizer["state"].keys() == next_optimizer["state"].keys()
    for parameter, previous_state in first_optimizer["state"].items():
        torch.testing.assert_close(previous_state, previous_optimizer["state"][parameter])
        assert previous_state["step"].item() == 1
        assert next_optimizer["state"][parameter]["step"].item() == 2
    torch.testing.assert_close(joint_mcts_head_state(model), first_heads)


def test_joint_mcts_malformed_snapshot_does_not_change_any_head():
    model, _ = _model_and_target()
    initial = joint_mcts_head_state(model)
    malformed = {name: torch.zeros_like(tensor) for name, tensor in initial.items()}
    malformed["value_head.0.bias"] = torch.zeros(1)
    with pytest.raises(ValueError, match="value_head.0.bias"):
        load_joint_mcts_head_state(model, malformed)
    current = joint_mcts_head_state(model)
    for name, tensor in current.items():
        torch.testing.assert_close(tensor, initial[name], rtol=0, atol=0)
