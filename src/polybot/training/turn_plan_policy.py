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
    comparison_index: int | None = None
    preference: float = 1.0
    preference_weight: float = 1.0
    value_features: torch.Tensor | None = None
    value_targets: torch.Tensor | None = None

    def __post_init__(self):
        if not isinstance(self.index, (int, np.integer)) or not 0 <= self.index < len(self.actions):
            raise ValueError("the policy target index must identify a legal action")
        if self.value_features is not None or self.value_targets is not None:
            features, targets = self.value_features, self.value_targets
            if (self.comparison_index is None or not isinstance(features, torch.Tensor)
                    or not isinstance(targets, torch.Tensor) or features.ndim != 3
                    or features.shape[0] == 0 or features.shape[1] != 2 or features.shape[2] == 0
                    or targets.shape != features.shape[:2] or not features.is_floating_point()
                    or not targets.is_floating_point() or not torch.isfinite(features).all()
                    or not torch.isfinite(targets).all() or (targets.abs() > 1).any()):
                raise ValueError("paired leaf values require two finite features and targets per world")
        if self.comparison_index is None:
            return
        if (not isinstance(self.comparison_index, (int, np.integer))
                or not 0 <= self.comparison_index < len(self.actions) or self.comparison_index == self.index):
            raise ValueError("the comparison index must identify a different legal action")
        if not 0 <= self.preference <= 1 or not 0 < self.preference_weight <= 1:
            raise ValueError("paired policy targets require a probability in [0, 1] and weight in (0, 1]")


def _legal_action_index(legal_ids, action_id):
    indices = np.flatnonzero(legal_ids == action_id)
    if len(indices) != 1:
        raise ValueError("turn plan policy target must identify a unique public legal action")
    return int(indices[0])


@torch.no_grad()
def encode_policy_target(model, training, packet, row, action_id, *, comparison_action_id=None):
    """Use exactly the observer packet used by the real policy decision."""
    public = compact_actions({name: value[row:row + 1] for name, value in packet.items()})
    legal_ids = public["action_id"][0, public["action_mask"][0].astype(bool)]
    selected = _legal_action_index(legal_ids, action_id)
    comparison = None if comparison_action_id is None else _legal_action_index(legal_ids, comparison_action_id)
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
    return TurnPlanPolicyTarget(actions.detach().cpu().clone(), policy.detach().cpu().clone(), selected, comparison)


def anchored_policy_loss(head, batch, device, anchor_weight):
    """Distil moves or paired preferences with a full legal-policy anchor."""
    actions = pad_sequence([row.actions for row in batch], batch_first=True).to(device)
    anchor = pad_sequence([row.probability for row in batch], batch_first=True).to(device)
    lengths = torch.tensor([len(row.actions) for row in batch], device=device)
    mask = torch.arange(actions.shape[1], device=device)[None, :] < lengths[:, None]
    targets = torch.tensor([row.index for row in batch], device=device)
    logits = head(actions).squeeze(-1).float().masked_fill(~mask, -torch.inf)
    log_prob = F.log_softmax(logits, dim=-1)
    # Padding has zero probability. Mask its log before multiplying.
    anchor_loss = -(anchor * log_prob.masked_fill(~mask, 0)).sum(dim=1).mean()
    pair_rows = [index for index, row in enumerate(batch) if row.comparison_index is not None]
    if pair_rows:
        pairs = [batch[index] for index in pair_rows]
        rows = torch.tensor(pair_rows, device=device)
        comparison = torch.tensor([pair.comparison_index for pair in pairs], device=device)
        preference = logits.new_tensor([pair.preference for pair in pairs])
        confidence = logits.new_tensor([pair.preference_weight for pair in pairs])
        log_odds = logits[rows, targets[rows]] - logits[rows, comparison]
        pair_loss = F.binary_cross_entropy_with_logits(log_odds, preference, reduction="none")
        move_loss = F.nll_loss(log_prob, targets, reduction="none")
        # A low-confidence pair has a smaller gradient even when it is the
        # only supervised example in the batch.
        supervised = move_loss.index_copy(0, rows, pair_loss * confidence).mean()
    else:
        supervised = F.nll_loss(log_prob, targets)
    return (1 - anchor_weight) * supervised + anchor_weight * anchor_loss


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
