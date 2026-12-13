"""Audit close plan decisions with paired games in the candidate's hypotheses."""

from __future__ import annotations

from collections import Counter
from math import isfinite
from typing import TYPE_CHECKING

from ..training.belief_recovery import random_stream_seed
from ..training.flat_experiments import isolated_rng
from ..training.turn_plan_value import _capture_key, _rollout_rng_seeds, _rollout_values

if TYPE_CHECKING:
    from ..planning.turn_plan import TurnPlanDiagnostic


class TurnPlanDiagnosticCollector:
    """Keep a bounded set led by a veto, then the closest misses."""

    def __init__(self, positions=6, repeats=3, temperature=0.5, max_actions=1600, batch_size=4):
        if min(positions, repeats, max_actions, batch_size) < 1:
            raise ValueError("turn-plan diagnostics require positive position, repeat and rollout limits")
        if not isfinite(temperature) or temperature < 0:
            raise ValueError("turn-plan diagnostics require a finite nonnegative rollout temperature")
        self.positions = positions
        self.repeats = repeats
        self.temperature = temperature
        self.max_actions = max_actions
        self.batch_size = batch_size
        self._selected = []
        self._seen = Counter()

    def capture(self, context, diagnostic: TurnPlanDiagnostic):
        key = _capture_key(context)
        if diagnostic.pair.player != key[2]:
            raise ValueError("turn-plan diagnostics received a pair for the wrong seat")
        if diagnostic.kind not in ("third_turn_veto", "below_threshold"):
            raise ValueError("unsupported turn-plan diagnostic selection")
        self._seen[diagnostic.kind] += 1
        captures = [item for item in self._selected if item[0] != key] + [(key, diagnostic)]
        vetoes = sorted((item for item in captures if item[1].kind == "third_turn_veto"), key=lambda item: item[0])
        close = sorted((item for item in captures if item[1].kind == "below_threshold"), key=_threshold_distance)
        self._selected = (vetoes[:1] + close + vetoes[1:])[:self.positions]

    def report(self, candidate, opponent, training, *, visible_action_history):
        """Continue both post-reply states with the same per-seat random streams."""
        seed = random_stream_seed(training.seed, 0x545044494147)
        jobs, outcomes = [], {}
        for key, diagnostic in self._selected:
            for repeat in range(self.repeats):
                for branch, leaf in enumerate((diagnostic.pair.raw, diagnostic.pair.alternative)):
                    moves = key[3] + leaf.actions_taken
                    if leaf.terminal is None and moves < training.max_moves:
                        jobs.append((key, branch, repeat, leaf))
                    elif leaf.terminal is not None and moves <= training.max_moves:
                        outcomes[key, branch, repeat] = float(leaf.terminal)

        error = None
        if jobs:
            modes = candidate.training, opponent.training
            try:
                candidate.eval()
                opponent.eval()
                with isolated_rng():
                    outcomes.update(_rollout_values(
                        (candidate, opponent), jobs, seed=seed, history=visible_action_history,
                        temperature=self.temperature, max_actions=self.max_actions, batch_size=self.batch_size,
                        match_max_moves=training.max_moves, description="diagnose paired turn-plan continuations",
                    ))
            except RuntimeError as failure:
                error = str(failure)
            finally:
                candidate.train(modes[0])
                opponent.train(modes[1])

        positions = [_position_report(key, diagnostic, outcomes, seed, self.repeats)
                     for key, diagnostic in self._selected]
        selected = len(positions)
        completed = sum(row["completed_paired_repeats"] for row in positions)
        planned = selected * self.repeats
        status = "complete"
        if error is not None:
            status = "continuation_failed"
        elif not selected:
            status = "no_matching_positions"
        elif completed < planned:
            status = "partial" if completed else "no_completed_pairs"
        report = {
            "status": status,
            "selected_positions": selected,
            "seen_by_kind": dict(self._seen),
            "selected_by_kind": dict(Counter(row["kind"] for row in positions)),
            "planned_paired_repeats": planned,
            "completed_paired_repeats": completed,
            "rollout_root_seed": str(seed),
            "rollout_temperature": self.temperature,
            "rollout_max_actions": self.max_actions,
            "continuation_start": "matched_belief_after_opponent_reply",
            "perspective": "root_seat",
            "score_gap": "alternative_minus_raw_after_value_scaling",
            "terminal_outcome_scale": {"loss": -1.0, "draw": 0.0, "win": 1.0},
            "initial_hypothesis_preference": {
                horizon: _preference_summary(positions, f"{horizon}_gap") for horizon in ("two_turn", "third_turn")
            },
            "positions": positions,
        }
        if error is not None:
            report["error"] = error
        return report


def _threshold_distance(item):
    key, diagnostic = item
    gap = diagnostic.hypotheses[0].two_turn_gain
    distance = float("inf") if gap is None else abs(diagnostic.min_gain - gap)
    return distance, key


def _preference_summary(positions, field):
    counts = Counter(dict.fromkeys(("agree", "disagree", "predicted_tie", "terminal_tie", "unavailable"), 0))
    for row in positions:
        predicted = row["hypotheses"][0][field]
        terminal = row["mean_terminal_gap"]
        if predicted is None or terminal is None:
            counts["unavailable"] += 1
        elif terminal == 0:
            counts["terminal_tie"] += 1
        elif predicted == 0:
            counts["predicted_tie"] += 1
        elif predicted * terminal > 0:
            counts["agree"] += 1
        else:
            counts["disagree"] += 1
    return dict(counts)


def _position_report(key, diagnostic, outcomes, seed, repeats):
    rollouts = []
    completed = []
    for repeat in range(repeats):
        raw = outcomes.get((key, 0, repeat))
        alternative = outcomes.get((key, 1, repeat))
        gap = None if raw is None or alternative is None else float(alternative - raw)
        if gap is not None:
            completed.append(gap)
        rollouts.append({
            "repeat": repeat,
            "seat_seeds": [str(stream) for stream in _rollout_rng_seeds(seed, key, repeat)],
            "raw_outcome": raw,
            "alternative_outcome": alternative,
            "gap": gap,
        })
    return {
        "map_seed": key[0],
        "game_index": key[1],
        "seat": key[2],
        "moves": key[3],
        "turn": diagnostic.pair.turn,
        "kind": diagnostic.kind,
        "decision_reason": diagnostic.reason,
        "decision_seed": str(diagnostic.seed),
        "raw_actions": list(diagnostic.raw_actions),
        "alternative_actions": list(diagnostic.alternative_actions),
        "min_gain": diagnostic.min_gain,
        "value_scale": diagnostic.value_scale,
        "hypotheses": [{
            "hypothesis_id": horizon.hypothesis_id,
            "two_turn_scores": horizon.two_turn_scores,
            "two_turn_gap": horizon.two_turn_gain,
            "third_turn_scores": horizon.third_turn_scores,
            "third_turn_gap": horizon.third_turn_gain,
            "third_turn_shadow": horizon.third_turn_shadow,
        } for horizon in diagnostic.hypotheses],
        "completed_paired_repeats": len(completed),
        "mean_terminal_gap": sum(completed) / len(completed) if completed else None,
        "outcomes": {
            "raw_better": sum(gap < 0 for gap in completed),
            "alternative_better": sum(gap > 0 for gap in completed),
            "same_result": sum(gap == 0 for gap in completed),
        },
        "rollouts": rollouts,
    }
