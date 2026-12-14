"""Distil executed planner overrides into the existing action scorer."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from ..data.full_actions import compact_actions
from ..data.polyenv_features import native_batch_to_tensors


@dataclass(frozen=True)
class TurnPlanPolicyTarget:
    actions: torch.Tensor
    probability: torch.Tensor
    index: int


@torch.no_grad()
def encode_policy_target(model, training, packet, row, action_id):
    """Use exactly the observer packet used by the real policy decision."""
    public = compact_actions({name: value[row:row + 1] for name, value in packet.items()})
    columns = np.flatnonzero(public["action_mask"][0])
    selected = np.flatnonzero(public["action_id"][0, columns] == action_id)
    if len(selected) != 1:
        raise ValueError("turn plan policy target must identify a unique public legal action")
    tensors = native_batch_to_tensors(
        public, next(model.parameters()).device, training.map_size, training.map_type,
    )
    state, tiles = model.encode_map(
        tensors.map_tokens, tensors.global_features, tensors.event_features,
        tensors.action_history, tensors.action_history_mask,
    )
    actions, _ = model.action_encoder(
        state, tiles, tensors.map_tokens, tensors.action_categorical,
        tensors.action_continuous, tensors.action_mask,
    )
    actions = actions[0, tensors.action_mask[0]]
    policy = model.shared_action_policy(actions).squeeze(-1).float().softmax(dim=-1)
    return TurnPlanPolicyTarget(actions.detach().cpu().clone(), policy.detach().cpu().clone(), int(selected[0]))


def anchored_policy_loss(head, batch, device, anchor_weight):
    """Train on executed planner moves with the incumbent raw policy as an anchor."""
    actions = pad_sequence([row.actions for row in batch], batch_first=True).to(device)
    anchor = pad_sequence([row.probability for row in batch], batch_first=True).to(device)
    lengths = torch.tensor([len(row.actions) for row in batch], device=device)
    mask = torch.arange(actions.shape[1], device=device)[None, :] < lengths[:, None]
    targets = torch.tensor([row.index for row in batch], device=device)
    logits = head(actions).squeeze(-1).float().masked_fill(~mask, -torch.inf)
    log_prob = F.log_softmax(logits, dim=-1)
    # Padding has zero probability. Mask its log before multiplying.
    anchor_loss = -(anchor * log_prob.masked_fill(~mask, 0)).sum(dim=1).mean()
    return (1 - anchor_weight) * F.nll_loss(log_prob, targets) + anchor_weight * anchor_loss


def fit_turn_plan_policy(model, examples, *, updates, batch_size, learning_rate, seed, anchor_weight=0.5):
    """Propose a new scorer using frozen action tokens and a raw-policy anchor."""
    head = model.shared_action_policy
    start = deepcopy(head.state_dict())
    rng = np.random.default_rng(seed)
    device = next(head.parameters()).device
    optimizer = torch.optim.AdamW(head.parameters(), lr=learning_rate, weight_decay=0.0)
    losses = []
    try:
        for _ in range(updates):
            indices = rng.choice(len(examples), size=min(batch_size, len(examples)), replace=False)
            batch = [examples[index] for index in indices]
            loss = anchored_policy_loss(head, batch, device, anchor_weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            if not torch.isfinite(norm) or not torch.isfinite(loss):
                return None, {"updates": len(losses), "reason": "nonfinite_policy_fit"}
            optimizer.step()
            losses.append(float(loss.detach()))
        return deepcopy(head.state_dict()), {"updates": len(losses), "mean_loss": float(np.mean(losses))}
    finally:
        head.load_state_dict(start)
        head.zero_grad(set_to_none=True)
