"""Admission arena for a fitted value head and two fixed controls."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict
from math import comb
from typing import Any

import numpy as np
import torch

from ..config import MCTSConfig, TrainingConfig
from ..models.policy_value_belief import PolicyValueBeliefNet
from ..planning.turn_reply import TurnReplyConfig
from .flat_experiments import isolated_rng
from .routed_self_play_pool import evaluate_matches_pool


_ARMS = ("old", "new", "zero")


def _paired_comparison(
    differences: np.ndarray,
    *,
    minimum_gain: float,
    confidence: float,
    seed: int,
) -> dict[str, Any]:
    """Measure gains using one observation per seat-swapped map."""
    count = len(differences)
    wins = int((differences > 0).sum())
    losses = int((differences < 0).sum())
    informative = wins + losses
    sign_p = (
        sum(comb(informative, k) for k in range(wins, informative + 1)) / 2**informative
        if informative else 1.0
    )
    gain = float(differences.mean()) if count else None
    lower = upper = None
    if count > 1:
        # A map-level percentile interval preserves the correlation between
        # its two seats and between the arms. Bound temporary storage even
        # when this report is reused for a large arena.
        rng = np.random.default_rng(seed)
        sampled = np.empty(4096, dtype=np.float64)
        block_size = max(1, min(len(sampled), 1_000_000 // count))
        for start in range(0, len(sampled), block_size):
            batch = min(block_size, len(sampled) - start)
            indices = rng.integers(count, size=(batch, count))
            sampled[start:start + batch] = differences[indices].mean(axis=1)
        tail = (1.0 - confidence) / 2.0
        lower, upper = [float(bound) for bound in np.quantile(sampled, (tail, 1.0 - tail))]
    passed = bool(
        gain is not None and gain > minimum_gain
        and lower is not None and lower > minimum_gain
        and sign_p <= 1.0 - confidence + 1e-12
    )
    return {
        "gain": gain,
        "gain_lower": lower,
        "gain_upper": upper,
        "positive_maps": wins,
        "negative_maps": losses,
        "tied_maps": count - informative,
        "sign_test_p": sign_p,
        "passed": passed,
    }


def evaluate_gameplay_value_stage(
    candidate: PolicyValueBeliefNet,
    opponent: PolicyValueBeliefNet,
    training: TrainingConfig,
    mcts: MCTSConfig,
    map_seeds: Sequence[int],
    *,
    old_head: Mapping[str, torch.Tensor],
    new_head: Mapping[str, torch.Tensor],
    leaf_value_scale: float = 1.0,
    opponent_value_scale: float = 1.0,
    min_paired_maps: int = 12,
    min_gain: float = 0.02,
    confidence: float = 0.95,
    max_truncated_fraction: float = 0.10,
    turn_reply: TurnReplyConfig | None = None,
    **pool_options: Any,
) -> dict[str, Any]:
    """Evaluate only value changes against one frozen raw opponent.

    All three arms swap seats on the same held-out maps. Old and new use
    the same nonzero leaf scale. The zero arm disables candidate neural
    value in the tree and turn-reply arbitration, preserving exact terminal
    outcomes and the simulated opponent's leaf scale.
    """
    schedule = tuple(int(seed) for seed in map_seeds)
    if len(schedule) < 2 or len(set(schedule)) != len(schedule):
        raise ValueError("the value arena requires at least two distinct map seeds")
    if any(not 0 < seed < 2**32 for seed in schedule):
        raise ValueError("value arena map seeds must fit positive uint32")
    if not 2 <= min_paired_maps <= len(schedule):
        raise ValueError("min_paired_maps must be between two and the scheduled map count")
    if not 0 < leaf_value_scale <= 1 or not 0 <= opponent_value_scale <= 1:
        raise ValueError("value scales require candidate in (0,1] and opponent in [0,1]")
    if not 0 <= min_gain < 1:
        raise ValueError("min_gain must be in [0,1)")
    if not 0.5 < confidence < 1:
        raise ValueError("confidence must be in (0.5,1)")
    if not 0 <= max_truncated_fraction < 1:
        raise ValueError("max_truncated_fraction must be in [0,1)")
    if candidate is opponent:
        raise ValueError("the raw opponent must be a separate frozen model")

    forbidden = set(map(int, pool_options.get("excluded_map_seeds", ())))
    if forbidden.intersection(schedule):
        raise ValueError("value arena includes a reserved training map")
    paired_seeds = [seed for seed in schedule for _ in range(2)]
    expected = {(seed, side) for seed in schedule for side in (0, 1)}
    original = {key: value.detach().clone() for key, value in candidate.value_head.state_dict().items()}
    # state_dict() can share storage with the live head. Snapshot all three
    # variants before swapping weights so one arm cannot mutate another.
    variants = {
        "old": {key: value.detach().clone() for key, value in old_head.items()},
        "new": {key: value.detach().clone() for key, value in new_head.items()},
        "zero": original,
    }
    scales = {"old": leaf_value_scale, "new": leaf_value_scale, "zero": 0.0}
    reply_scales = {"old": 1.0, "new": 1.0, "zero": 0.0}
    was_training = candidate.training, opponent.training
    arms = {}
    outcomes = {}
    try:
        with isolated_rng():
            candidate.eval()
            opponent.eval()
            for name in _ARMS:
                candidate.value_head.load_state_dict(variants[name])
                games: list[Mapping[str, Any]] = []
                reply_options = {} if turn_reply is None else {
                    "turn_reply": turn_reply, "turn_reply_value_scale": reply_scales[name],
                }
                result = evaluate_matches_pool(
                    candidate, opponent, training, mcts, len(paired_seeds),
                    **{
                        **pool_options,
                        "model_a_uses_mcts": True,
                        "model_b_uses_mcts": False,
                        "map_seeds": paired_seeds,
                        "replace_failed_pairs": False,
                        "leaf_value_scale": scales[name],
                        "opponent_leaf_value_scale": opponent_value_scale,
                        "model_a_label": f"{name} value",
                        "model_b_label": "frozen raw opponent",
                        "game_callback": games.append,
                        **reply_options,
                    },
                )
                by_seat = {(int(row["map_seed"]), int(row["model_a_player"])): row for row in games}
                valid = (
                    bool(result.get("valid"))
                    and list(result.get("evaluated_map_seeds", ())) == paired_seeds
                    and len(games) == len(expected)
                    and by_seat.keys() == expected
                    and all(float(row["score_a"]) in (0.0, 0.5, 1.0) for row in games)
                )
                outcomes[name] = by_seat if valid else {}
                arms[name] = {
                    "valid": valid,
                    "invalid_reason": (
                        None if valid else result.get("invalid_reason") or "invalid map, seat or score schedule"
                    ),
                    "completed_games": int(result.get("completed_games", len(games))),
                    "truncated_games": sum(bool(row["truncated"]) for row in games),
                    "terminal_games": sum(not bool(row["truncated"]) for row in games),
                    "invalid_details": result.get("belief_failure_details"),
                }
                if turn_reply is not None:
                    arms[name]["turn_reply_metrics"] = {
                        key: value for key, value in result.items() if key.startswith("turn_reply_")
                    }
    finally:
        candidate.value_head.load_state_dict(original)
        candidate.train(was_training[0])
        opponent.train(was_training[1])

    valid_arms = all(arm["valid"] for arm in arms.values())
    terminal_maps = []
    truncated_maps = []
    paired_scores: dict[str, list[float]] = {name: [] for name in _ARMS}
    for seed in schedule if valid_arms else ():
        pairs = {name: [outcomes[name][seed, side] for side in (0, 1)] for name in _ARMS}
        if any(row["truncated"] for pair in pairs.values() for row in pair):
            truncated_maps.append(seed)
            continue
        terminal_maps.append(seed)
        for name, pair in pairs.items():
            paired_scores[name].append(sum(float(row["score_a"]) for row in pair) / 2.0)
    comparisons = {
        f"new_vs_{control}": _paired_comparison(
            np.asarray(paired_scores["new"]) - np.asarray(paired_scores[control]),
            minimum_gain=min_gain, confidence=confidence, seed=int(training.seed),
        )
        for control in ("old", "zero")
    }
    truncated_fraction = len(truncated_maps) / len(schedule) if valid_arms else None
    if not valid_arms:
        reason = "invalid_evaluation"
    elif truncated_fraction > max_truncated_fraction:
        reason = "too_many_truncated_maps"
    elif len(terminal_maps) < min_paired_maps:
        reason = "insufficient_terminal_maps"
    elif not all(row["passed"] for row in comparisons.values()):
        reason = "new_value_not_better_than_both"
    else:
        reason = "accepted"
    report = {
        "valid": valid_arms and bool(terminal_maps),
        "accepted": reason == "accepted",
        "reason": reason,
        "arms": arms,
        "simulations": mcts.simulations,
        "leaf_value_scales": scales,
        "opponent_value_scale": opponent_value_scale,
        "planned_map_seeds": list(schedule),
        "compared_map_seeds": terminal_maps,
        "compared_games_per_arm": 2 * len(terminal_maps),
        "truncated_map_seeds": truncated_maps,
        "truncated_map_fraction": truncated_fraction,
        "paired_scores": {
            name: float(np.mean(scores)) if scores else None for name, scores in paired_scores.items()
        },
        "paired_map_scores": [
            {
                "map_seed": seed,
                "scores_by_player": {
                    name: [float(outcomes[name][seed, side]["score_a"]) for side in (0, 1)]
                    for name in _ARMS
                },
                **{name: paired_scores[name][index] for name in _ARMS},
            }
            for index, seed in enumerate(terminal_maps)
        ],
        "comparisons": comparisons,
        "thresholds": {
            "min_gain": min_gain,
            "min_paired_maps": min_paired_maps,
            "confidence": confidence,
            "max_truncated_fraction": max_truncated_fraction,
        },
    }
    if turn_reply is not None:
        report.update(turn_reply=asdict(turn_reply), turn_reply_value_scales=reply_scales)
    return report
