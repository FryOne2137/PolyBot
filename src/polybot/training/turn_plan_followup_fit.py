"""Fit the shared value head on exact states after the simulated follow-up."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

import numpy as np
import torch

from .flat_value import _paired_metrics, _paired_value_tensors, fit_paired_value_heads
from .turn_plan_value import _checked_pairs


def _sample_pairs(pairs, limit, rng):
    if limit >= len(pairs):
        return pairs
    return [pairs[int(index)] for index in rng.choice(len(pairs), size=limit, replace=False)]


def _informative_keys(pairs):
    return {key for key, (raw, alternative) in pairs.items() if raw.return_target != alternative.return_target}


def fit_turn_plan_followup_value(
    candidate, replay, selection, followup_replay, followup_selection, settings, *,
    seed, minimum_informative_pairs=6,
):
    """Propose a head ranked on independent follow-up pairs, with a bounded two-turn anchor."""
    if settings.value_batch_size < 2 or minimum_informative_pairs < 1:
        raise ValueError("turn-plan follow-up fitting needs a positive pair budget")
    width = candidate.config.d_model
    anchors = _checked_pairs(replay, width)
    anchor_selection = _checked_pairs(selection, width)
    training = _checked_pairs(followup_replay, width, to_root_sign=-1)
    held = _checked_pairs(followup_selection, width, to_root_sign=-1)
    if {key[0] for key in anchors.keys() | training.keys()} & {key[0] for key in anchor_selection.keys() | held.keys()}:
        raise ValueError("turn-plan training and selection maps must be disjoint across horizons")

    train_info = _informative_keys(training)
    held_info = _informative_keys(held)
    train_maps = len({key[0] for key in train_info})
    held_maps = len({key[0] for key in held_info})
    report = {
        "selection_horizon": 3,
        "selection_target_perspective": "leaf_to_play",
        "selection_gap_perspective": "root_seat",
        "train_pairs": len(training),
        "selection_pairs": len(held),
        "train_informative_pairs": len(train_info),
        "selection_informative_pairs": len(held_info),
        "train_informative_maps": train_maps,
        "selection_informative_maps": held_maps,
        "two_turn_replay_pairs": len(anchors),
        "two_turn_selection_pairs": len(anchor_selection),
        "two_turn_anchor_pairs": 0,
        "followup_train_pairs_used": 0,
        "updates": 0,
        "selected_updates": 0,
        "reason": "insufficient_informative_pairs",
    }
    if min(len(train_info), len(held_info)) < minimum_informative_pairs or min(train_maps, held_maps) < 2:
        return None, report

    rng = np.random.default_rng(seed)
    decisive = [pair for key, pair in training.items() if key in train_info]
    ties = [pair for key, pair in training.items() if key not in train_info]
    followup_batch = decisive + _sample_pairs(ties, len(decisive), rng)
    anchor_batch = _sample_pairs(list(anchors.values()), len(followup_batch) // 2, rng)
    # A decision can appear in both datasets. Its two paired observations at
    # each horizon must stay together when the optimiser constructs batches.
    mixed_replay = [row for pair in followup_batch for row in pair]
    mixed_replay.extend(replace(row, game_key=(*row.game_key, 2)) for pair in anchor_batch for row in pair)
    report.update(two_turn_anchor_pairs=len(anchor_batch), followup_train_pairs_used=len(followup_batch))

    best = None
    reference = None
    updates = 0

    def record(_, step, numbers):
        nonlocal best, reference, updates
        measured = numbers["selection"]
        updates = max(updates, step)
        if not measured["valid"] or measured["preference_accuracy"] is None:
            return
        rank = measured["preference_accuracy"], -measured["informative_gap_rmse"], -measured["value_mse"]
        if step == 0:
            reference = rank
            report["before"] = measured
        elif reference is not None and rank > reference and (best is None or rank > best[0]):
            best = rank, deepcopy(candidate.value_head.state_dict()), step, measured

    was_training = candidate.training
    try:
        fit_paired_value_heads(
            candidate, mixed_replay, followup_selection, settings, seed=seed, difference_weight=1.0,
            loss_variants=("mse_delta",), preserve_reference=True, update_callback=record, balance_by_phase=False,
        )
        if anchor_selection:
            examples = [row for pair in anchor_selection.values() for row in pair]
            states, targets, signs, _ = _paired_value_tensors(examples, next(candidate.parameters()).device)
            with torch.no_grad():
                original = deepcopy(candidate.value_head.state_dict())
                try:
                    before = candidate.value_head(states).squeeze(-1).float()
                    report["two_turn_before"] = _paired_metrics(before, targets, signs, examples, 1.0)
                    if best is not None:
                        candidate.value_head.load_state_dict(best[1])
                        after = candidate.value_head(states).squeeze(-1).float()
                        report["two_turn_after"] = _paired_metrics(after, targets, signs, examples, 1.0)
                finally:
                    candidate.value_head.load_state_dict(original)
    finally:
        candidate.train(was_training)
    report.update(updates=updates, reason="selection_not_improved", after=report.get("before"))
    if best is None:
        return None, report
    _, head, step, measured = best
    report.update(reason="selection_improved", after=measured, selected_updates=step)
    return head, report
