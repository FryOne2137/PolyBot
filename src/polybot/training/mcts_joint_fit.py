"""Fit the three MCTS heads from verified moves and training-only game labels."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy

import numpy as np
import torch
from torch.nn import functional as F

from ..config import TrainingConfig
from ..data.polyenv_features import stack_examples
from .optimisation import (
    belief_entity_consistency_loss,
    belief_loss,
    bridge_constraint_loss,
    engine_action_constraint_belief_loss,
)
from .replay_buffer import TrainingExample
from .turn_plan_policy import TurnPlanPolicyTarget, anchored_policy_loss


_HEAD_PREFIXES = ("shared_action_policy.", "value_head.", "belief_")


def joint_mcts_head_variants(incumbent, fitted):
    """Compare the joint fit and each fitted head against the same starting weights."""
    yield "joint", fitted
    for head, prefix in zip(("policy", "value", "belief"), _HEAD_PREFIXES, strict=True):
        yield head, {
            name: fitted[name] if name.startswith(prefix) else tensor
            for name, tensor in incumbent.items()
        }


def joint_mcts_head_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Snapshot the independently trained heads, including their buffers."""
    return {
        name: tensor.detach().clone()
        for name, tensor in model.state_dict().items() if name.startswith(_HEAD_PREFIXES)
    }


@torch.no_grad()
def load_joint_mcts_head_state(model: torch.nn.Module, state: Mapping[str, torch.Tensor]) -> None:
    """Install a complete, validated head snapshot while keeping the encoder intact."""
    heads = {name: tensor for name, tensor in model.state_dict().items() if name.startswith(_HEAD_PREFIXES)}
    if heads.keys() != state.keys():
        raise ValueError("joint MCTS snapshot must contain exactly the model's policy, value and belief heads")
    for name, tensor in heads.items():
        source = state[name]
        if not isinstance(source, torch.Tensor) or tensor.shape != source.shape or tensor.dtype != source.dtype:
            raise ValueError(f"joint MCTS snapshot has incompatible tensor {name}")
    for name, tensor in heads.items():
        tensor.copy_(state[name])


def _auxiliary_loss(candidate, batch, training, *, use_engine_constraint):
    # Full-map tokens are targets for the belief loss. They never enter forward.
    output = candidate(
        batch["map_tokens"], batch["global_features"], batch["action_categorical"],
        batch["action_continuous"], batch["action_mask"], batch["event_features"],
        action_history=batch["action_history"], action_history_mask=batch["action_history_mask"],
    )
    terminal = batch["value_loss_weight"] > 0
    weights = batch["value_loss_weight"][terminal]
    errors = F.smooth_l1_loss(output.value[terminal], batch["value_target"][terminal], reduction="none")
    value = (errors * weights).sum() / weights.sum()
    belief = belief_loss(
        output.belief_logits, batch["full_map_target"], batch["hidden_mask"],
        batch["action_categorical"], batch["action_mask"], training.legal_action_belief_weight,
        presence_focal_gamma=training.belief_presence_focal_gamma,
    )
    consistency = belief_entity_consistency_loss(output.belief_logits, batch["hidden_mask"])
    bridge = bridge_constraint_loss(
        output.belief_logits[19], batch["map_tokens"], batch["full_map_target"], batch["hidden_mask"],
        batch["action_categorical"], batch["action_mask"], training.map_size,
    )
    engine_constraint = belief.new_zeros(())
    if use_engine_constraint:
        engine_constraint = engine_action_constraint_belief_loss(
            output.belief_logits, batch, presence_focal_gamma=training.belief_presence_focal_gamma,
        )
    return value, belief, consistency, bridge, engine_constraint


def _paired_value_loss(value_head, pairs, device):
    features = torch.cat([row.value_features.detach() for row in pairs]).to(device=device, dtype=torch.float32)
    targets = torch.cat([row.value_targets.detach() for row in pairs]).to(device=device, dtype=torch.float32)
    values = value_head(features).squeeze(-1)
    return F.smooth_l1_loss(values[:, 1] - values[:, 0], targets[:, 1] - targets[:, 0])


def fit_joint_mcts_heads(
    candidate: torch.nn.Module,
    policy_examples: Sequence[TurnPlanPolicyTarget],
    auxiliary_examples: Sequence[TrainingExample],
    training: TrainingConfig,
    *,
    updates: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
    anchor_weight: float = 0.5,
    optimizer_state: dict | None = None,
    optimizer_state_out: dict | None = None,
) -> tuple[dict[str, torch.Tensor] | None, dict]:
    """Propose fitted heads and optionally snapshot AdamW state for the next block."""
    head_weights = (training.policy_weight, training.value_weight, training.belief_weight)
    if (updates < 1 or batch_size < 1 or not np.isfinite(learning_rate) or learning_rate <= 0
            or not 0 <= anchor_weight < 1 or not all(np.isfinite(weight) and weight > 0 for weight in head_weights)):
        raise ValueError("joint MCTS fitting requires positive head losses, learning rate and batch budgets")
    constraint_weight = training.engine_action_constraint_weight
    constraint_fraction = training.engine_action_constraint_replay_fraction
    if not np.isfinite(constraint_weight) or constraint_weight < 0 or not 0 <= constraint_fraction <= 1:
        raise ValueError("joint MCTS fitting requires valid engine constraint weight and replay fraction")
    value_rows = [i for i, example in enumerate(auxiliary_examples) if example.value_loss_weight > 0]
    belief_rows = [i for i, example in enumerate(auxiliary_examples) if np.any(example.hidden_mask)]
    constraint_mask = np.asarray([
        row.engine_action_constraint_tiles is not None
        and np.any(row.hidden_mask & row.engine_action_constraint_tiles)
        for row in auxiliary_examples
    ], dtype=bool)
    constraint_rows = np.flatnonzero(constraint_mask)
    constraint_quota = round(batch_size * constraint_fraction) if constraint_weight > 0 else 0
    paired = [example for example in policy_examples if example.comparison_index is not None]
    paired_value_examples = [example for example in paired if example.value_features is not None]
    if any(row.value_features.shape[-1] != candidate.config.d_model for row in paired_value_examples):
        raise ValueError("paired leaf value features do not match the model width")
    report = {
        "updates": 0, "policy_updates": 0, "value_updates": 0, "belief_updates": 0,
        "terminal_value_examples": len(value_rows), "hidden_belief_examples": len(belief_rows),
        "engine_action_constraint_examples": len(constraint_rows), "engine_action_constraint_samples": 0,
        "verified_policy_examples": len(policy_examples),
        "paired_policy_examples": len(paired),
        "raw_preferred_policy_examples": sum(example.preference < 0.5 for example in paired),
        "alternative_preferred_policy_examples": sum(example.preference > 0.5 for example in paired),
        "paired_value_examples": len(paired_value_examples), "paired_value_samples": 0,
    }
    if not policy_examples or not value_rows or not belief_rows:
        return None, {**report, "reason": "insufficient_joint_training_labels"}

    start = joint_mcts_head_state(candidate)
    parameter_states = [
        (parameter, parameter.requires_grad, parameter.grad, name.startswith(_HEAD_PREFIXES))
        for name, parameter in candidate.named_parameters()
    ]
    module_modes = [(module, module.training) for module in candidate.modules()]
    head_parameters = [parameter for parameter, _, _, in_head in parameter_states if in_head]
    device = next(candidate.parameters()).device
    rng = np.random.default_rng(seed)
    all_aux = np.arange(len(auxiliary_examples))
    losses = []
    try:
        candidate.eval()
        for parameter, _, _, in_head in parameter_states:
            parameter.requires_grad_(in_head)
        optimizer = torch.optim.AdamW(head_parameters, lr=learning_rate, weight_decay=0)
        if optimizer_state is not None:
            optimizer.load_state_dict(deepcopy(optimizer_state))
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
        for _ in range(updates):
            policy_indices = rng.choice(len(policy_examples), size=min(batch_size, len(policy_examples)), replace=False)
            policy_batch = [policy_examples[index] for index in policy_indices]
            # Give every step both kinds of auxiliary supervision. They can come
            # from separate observations when a terminal game has no fog left.
            required = np.unique((rng.choice(value_rows), rng.choice(belief_rows)))
            if constraint_quota and constraint_rows.size:
                focus = np.setdiff1d(constraint_rows, required, assume_unique=True)
                requested = constraint_quota - int(constraint_mask[required].sum())
                reserve = min(requested, batch_size - len(required), len(focus))
                if reserve > 0:
                    required = np.concatenate((required, rng.choice(focus, size=reserve, replace=False)))
            remaining = np.setdiff1d(all_aux, required, assume_unique=True)
            extra = rng.choice(remaining, size=min(max(0, batch_size - len(required)), len(remaining)), replace=False)
            auxiliary_indices = np.concatenate((required, extra))
            constraint_samples = int(constraint_mask[auxiliary_indices].sum()) if constraint_weight > 0 else 0
            auxiliary_batch = stack_examples([auxiliary_examples[index] for index in auxiliary_indices], device)
            optimizer.zero_grad(set_to_none=True)
            policy = anchored_policy_loss(candidate.shared_action_policy, policy_batch, device, anchor_weight)
            value, belief, consistency, bridge, engine_constraint = _auxiliary_loss(
                candidate, auxiliary_batch, training, use_engine_constraint=constraint_samples > 0,
            )
            value_pairs = [row for row in policy_batch if row.value_features is not None]
            gap = _paired_value_loss(candidate.value_head, value_pairs, device) if value_pairs else value.new_zeros(())
            total = (
                training.policy_weight * policy + training.value_weight * (value + 0.25 * gap)
                + training.belief_weight * belief
                + training.belief_entity_consistency_weight * consistency + training.bridge_constraint_weight * bridge
                + constraint_weight * engine_constraint
            )
            if not torch.isfinite(total):
                return None, {**report, "reason": "nonfinite_joint_fit"}
            total.backward()
            norm = torch.nn.utils.clip_grad_norm_(head_parameters, 1.0)
            if not torch.isfinite(norm):
                return None, {**report, "reason": "nonfinite_joint_fit"}
            optimizer.step()
            losses.append(torch.stack((total, policy, value, belief, consistency, bridge, engine_constraint, gap)).detach())
            report["engine_action_constraint_samples"] += constraint_samples
            report["paired_value_samples"] += sum(row.value_features.shape[0] for row in value_pairs)
            completed = len(losses)
            report.update(updates=completed, policy_updates=completed, value_updates=completed, belief_updates=completed)
        proposal = joint_mcts_head_state(candidate)
        if any(not torch.isfinite(tensor).all() for tensor in proposal.values()):
            return None, {**report, "reason": "nonfinite_joint_fit"}
        metrics = torch.stack(losses).mean(dim=0).cpu().tolist()
        names = (
            "loss", "policy_loss", "value_loss", "belief_loss", "belief_consistency_loss", "belief_bridge_loss",
            "engine_action_constraint_loss", "paired_value_gap_loss",
        )
        report.update({f"mean_{name}": value for name, value in zip(names, metrics, strict=True)})
        if optimizer_state_out is not None:
            state = optimizer.state_dict()
            if any(
                not torch.isfinite(value).all()
                for values in state["state"].values() for value in values.values()
                if isinstance(value, torch.Tensor)
            ):
                return None, {**report, "reason": "nonfinite_joint_fit"}
            snapshot = deepcopy(state)
            optimizer_state_out.clear()
            optimizer_state_out.update(snapshot)
        return proposal, {**report, "reason": "joint_fit_complete"}
    finally:
        load_joint_mcts_head_state(candidate, start)
        for parameter, requires_grad, original_grad, _ in parameter_states:
            parameter.requires_grad_(requires_grad)
            parameter.grad = original_grad
        for module, was_training in module_modes:
            module.training = was_training
