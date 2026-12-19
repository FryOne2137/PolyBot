"""Fit the policy scorer from outcome-checked native MCTS moves."""

from __future__ import annotations

from contextlib import closing
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from io import BytesIO
from math import ceil
import sqlite3

import numpy as np
import torch

from ..evaluation.mcts_benchmark import _terminal_map_scores, run_paired_pool_arm
from ..infrastructure.model_io import save_model
from .flat_experiments import model_fingerprint
from .mcts_joint_fit import (
    fit_joint_mcts_heads,
    joint_mcts_head_state,
    joint_mcts_head_variants,
    load_joint_mcts_head_state,
)
from .mcts_joint_replay import joint_aux_replay
from .mcts_policy_pairs import collect_mcts_policy_pairs
from .mcts_value_stage import _fingerprint, _fresh_map_seed
from .mcts_value_stage_arena import _paired_comparison
from .turn_plan_policy import TurnPlanPolicyTarget, fit_turn_plan_policy


@dataclass(frozen=True)
class MCTSPolicyCurriculum:
    collection_maps: int = 12
    arena_maps: int = 16
    minimum_arena_maps: int = 12
    positions_per_game: int = 3
    hypotheses: int = 2
    rollout_repeats: int = 3
    rollout_temperature: float = 0.5
    rollout_max_actions: int = 1600
    rollout_batch_size: int | None = None
    minimum_paired_repeats: int = 3
    minimum_positive_positions: int = 12
    policy_updates: int = 96
    policy_learning_rate: float = 0.0001
    policy_anchor_weight: float = 0.75
    minimum_gain: float = 0.02
    replay_only: bool = False
    arena_max_moves: int | None = None
    policy_fit_attempts: int = 1
    candidate_screen_maps: int = 8
    screen_only: bool = False
    candidate_screen_finalists: int = 3
    candidate_confirmation_maps: int = 0
    policy_fit_blocks: int = 0
    arena_on_positive_screen: bool = False
    rollout_max_repeats: int | None = None
    rollout_tie_extension_fraction: float = 0.25
    completed_plan_targets: bool = False

    def __post_init__(self):
        if self.collection_maps < 2 or not 2 <= self.minimum_arena_maps <= self.arena_maps:
            raise ValueError("invalid native MCTS collection or arena map budget")
        if min(self.positions_per_game, self.hypotheses, self.rollout_repeats, self.rollout_max_actions,
               self.minimum_positive_positions, self.policy_updates) < 1:
            raise ValueError("native MCTS policy and rollout budgets must be positive")
        if self.rollout_batch_size is not None and self.rollout_batch_size < 1:
            raise ValueError("terminal rollout batch size must be positive")
        if self.rollout_max_repeats is not None and self.rollout_max_repeats < self.rollout_repeats:
            raise ValueError("maximum rollout repeats must be at least the initial rollout repeats")
        if not np.isfinite(self.rollout_tie_extension_fraction) or not 0 <= self.rollout_tie_extension_fraction <= 1:
            raise ValueError("rollout tie extension fraction must be finite and between zero and one")
        if self.arena_max_moves is not None and self.arena_max_moves < 1:
            raise ValueError("arena move limit must be positive")
        if self.policy_fit_attempts < 1 or self.candidate_screen_maps < 2:
            raise ValueError("candidate selection requires positive fit attempts and at least two screen maps")
        if self.candidate_screen_finalists < 1 or (
            self.candidate_confirmation_maps != 0 and self.candidate_confirmation_maps < 2
        ):
            raise ValueError("candidate confirmation requires at least one finalist and zero or at least two maps")
        if self.policy_fit_blocks != 0 and self.policy_fit_blocks < 2:
            raise ValueError("policy fit blocks must be zero or at least two")
        if self.policy_fit_blocks and self.policy_fit_attempts != 1:
            raise ValueError("use fit blocks or multiple independent fit attempts")
        if (self.screen_only or self.candidate_confirmation_maps) and not self.screens_candidates:
            raise ValueError("screen-only and candidate confirmation require fit blocks or multiple fit attempts")
        if self.arena_on_positive_screen and (self.screen_only or not self.candidate_confirmation_maps):
            raise ValueError("an arena after a positive screen requires candidate confirmation and arena evaluation")
        if not 2 <= self.minimum_paired_repeats <= self.hypotheses * self.rollout_repeats:
            raise ValueError("paired continuation budget cannot meet the label threshold")
        if not np.isfinite(self.rollout_temperature) or self.rollout_temperature <= 0:
            raise ValueError("rollout temperature must be finite and positive")
        if not np.isfinite(self.policy_learning_rate) or self.policy_learning_rate <= 0:
            raise ValueError("policy learning rate must be finite and positive")
        if not 0 <= self.policy_anchor_weight < 1 or not 0 <= self.minimum_gain < 1:
            raise ValueError("invalid policy anchor weight or admission margin")

    @property
    def screens_candidates(self):
        return self.policy_fit_blocks > 0 or self.policy_fit_attempts > 1

    @property
    def adaptive_rollouts_enabled(self):
        return self.rollout_max_repeats is not None and self.rollout_max_repeats > self.rollout_repeats


def _reserve_map_schedules(path, requests):
    with closing(sqlite3.connect(path, timeout=30)) as database, database:
        database.execute("CREATE TABLE IF NOT EXISTS maps (seed INTEGER PRIMARY KEY, split TEXT NOT NULL)")
        database.execute("BEGIN IMMEDIATE")
        reserved = {seed for (seed,) in database.execute("SELECT seed FROM maps")}
        schedules = {}
        for split, preferred, count in requests:
            start = _fresh_map_seed(preferred, 2 * count, reserved)
            maps = tuple(range(start, start + count))
            database.executemany("INSERT INTO maps VALUES (?, ?)", ((value, split) for value in maps))
            schedules[split] = maps
            reserved.update(maps)
        return schedules


def _reserve_maps(path, seed, evaluation_seed, settings, *, screen_candidates=False):
    requests = []
    if not settings.replay_only:
        requests.append(("mcts_policy_train", seed, settings.collection_maps))
    if not settings.screen_only and not settings.arena_on_positive_screen:
        requests.append(("mcts_policy_arena", evaluation_seed, settings.arena_maps))
    if screen_candidates:
        requests.append(("mcts_policy_selection", evaluation_seed, settings.candidate_screen_maps))
        if settings.candidate_confirmation_maps:
            requests.append(("mcts_policy_confirmation", evaluation_seed, settings.candidate_confirmation_maps))
    schedules = _reserve_map_schedules(path, requests)
    return (
        schedules.get("mcts_policy_train", ()),
        schedules.get("mcts_policy_selection", ()),
        schedules.get("mcts_policy_confirmation", ()),
        schedules.get("mcts_policy_arena", ()),
    )


def _policy_replay(path, identity, examples, map_seeds, training_maps, capacity=2048):
    payloads = []
    for seed, row in zip(map_seeds, examples, strict=True):
        if seed not in training_maps:
            raise ValueError("policy target does not belong to this round's collection maps")
        with BytesIO() as data:
            comparison = {}
            if row.comparison_index is not None:
                comparison = {
                    "comparison_index": row.comparison_index, "preference": row.preference,
                    "preference_weight": row.preference_weight,
                }
                if row.value_features is not None:
                    comparison["value_features"] = row.value_features.detach().cpu().numpy()
                    comparison["value_targets"] = row.value_targets.detach().cpu().numpy()
            np.savez_compressed(
                data, actions=row.actions.numpy(), probability=row.probability.numpy(), index=row.index, **comparison,
            )
            payloads.append((identity, int(seed), data.getvalue()))
    with closing(sqlite3.connect(path, timeout=30)) as database, database:
        database.execute("""
            CREATE TABLE IF NOT EXISTS mcts_policy_targets (
                id INTEGER PRIMARY KEY, identity TEXT NOT NULL, map_seed INTEGER NOT NULL, payload BLOB NOT NULL
            )
        """)
        database.execute("CREATE INDEX IF NOT EXISTS mcts_policy_identity ON mcts_policy_targets(identity, id)")
        database.executemany(
            "INSERT INTO mcts_policy_targets (identity, map_seed, payload) VALUES (?, ?, ?)", payloads,
        )
        database.execute("""
            DELETE FROM mcts_policy_targets WHERE identity = ? AND id <
            (SELECT id FROM mcts_policy_targets WHERE identity = ? ORDER BY id DESC LIMIT 1 OFFSET ?)
        """, (identity, identity, capacity - 1))
        rows = database.execute("""
            SELECT targets.map_seed, targets.payload FROM mcts_policy_targets AS targets
            JOIN maps ON targets.map_seed = maps.seed
            WHERE targets.identity = ? AND maps.split = 'mcts_policy_train'
            ORDER BY targets.id
        """, (identity,)).fetchall()
    targets, maps = [], set()
    for seed, payload in rows:
        with np.load(BytesIO(payload), allow_pickle=False) as data:
            comparison = {}
            if "comparison_index" in data:
                comparison = {
                    "comparison_index": int(data["comparison_index"]), "preference": float(data["preference"]),
                    "preference_weight": float(data["preference_weight"]),
                }
                if "value_features" in data:
                    comparison["value_features"] = torch.from_numpy(data["value_features"])
                    comparison["value_targets"] = torch.from_numpy(data["value_targets"])
            targets.append(TurnPlanPolicyTarget(
                torch.from_numpy(data["actions"]), torch.from_numpy(data["probability"]), int(data["index"]), **comparison,
            ))
        maps.add(seed)
    return targets, maps


def _policy_arena(arms, maps, settings):
    required = ("old_raw", "old_mcts", "new_raw", "new_mcts")
    summaries = {name: arms[name][0] for name in required}
    map_scores = {name: _terminal_map_scores(*arms[name]) for name in required}
    terminal_maps = [seed for seed in maps if all(seed in scores for scores in map_scores.values())]
    minimum_terminal_maps = max(settings.minimum_arena_maps, ceil(0.90 * len(maps)))
    invalid_reason = next(
        (
            f"{name}: {result.get('invalid_reason') or 'evaluation incomplete'}"
            for name, result in summaries.items()
            if not (result["valid"] or result.get("partial_evaluation"))
        ),
        None,
    )
    if invalid_reason is None and len(terminal_maps) < minimum_terminal_maps:
        invalid_reason = "insufficient common terminal maps"
    valid = invalid_reason is None
    terminal_scores = {
        name: np.asarray([scores[seed] for seed in terminal_maps]) for name, scores in map_scores.items()
    }

    def compare(candidate, baseline, margin):
        result = _paired_comparison(
            candidate - baseline, minimum_gain=margin, confidence=0.95, seed=maps[0],
        )
        return {**result, "passed": valid and result["passed"]}

    comparisons = {
        f"new_mcts_vs_{control}": compare(terminal_scores["new_mcts"], terminal_scores[control], settings.minimum_gain)
        for control in ("old_mcts", "new_raw", "old_raw")
    }
    comparisons["new_mcts_vs_opponent"] = compare(terminal_scores["new_mcts"], 0.5, 0.0)
    failed = [name for name, result in comparisons.items() if not result["passed"]]
    comparisons["new_raw_vs_old_raw"] = compare(
        terminal_scores["new_raw"], terminal_scores["old_raw"], settings.minimum_gain,
    )
    return {
        "valid": valid, "passed": not failed, "terminal_maps": terminal_maps,
        "planned_maps": len(maps), "minimum_terminal_maps": minimum_terminal_maps,
        "terminal_maps_per_arm": {name: sum(seed in scores for seed in maps) for name, scores in map_scores.items()},
        "failed_comparisons": failed,
        "invalid_reason": invalid_reason,
        "terminal_scores": {name: float(values.mean()) if len(values) else None
                            for name, values in terminal_scores.items()},
        "comparisons": comparisons,
        "arms": summaries,
        "games": {name: arms[name][1] for name in required},
    }


def _screen_belief_report(result):
    checked = int(result.get("three_turn_checked_belief_roots", 0))
    distinct = int(result.get("three_turn_two_distinct_belief_roots", 0))
    return {
        "checked_roots": checked,
        "two_distinct_roots": distinct,
        "two_distinct_fraction": distinct / checked if checked else None,
        "skipped_pair_events": result.get("evaluation_skipped_pair_events", []),
    }


def _screen_policy_variants(variants, apply_head, incumbent, play, maps, report, *, phase, observe=None):
    """Rank variants on identical terminal pairs for one stage of selection."""
    minimum = max(2, ceil(0.75 * len(maps)))
    incumbent_result, incumbent_games = play(f"{phase} incumbent", True, maps)
    incumbent_scores = _terminal_map_scores(incumbent_result, incumbent_games)
    report.update(
        map_seeds=list(maps), minimum_common_maps=minimum, incumbent_terminal_maps=len(incumbent_scores), variants=[],
        incumbent_belief=_screen_belief_report(incumbent_result),
    )
    if len(incumbent_scores) < minimum:
        report["reason"] = "insufficient_incumbent_screen_maps"
        return []

    eligible = []
    try:
        for variant, snapshot, metrics in variants:
            apply_head(snapshot)
            result, games = play(f"{phase} {variant['variant']}", True, maps)
            scores = _terminal_map_scores(result, games)
            common = incumbent_scores.keys() & scores.keys()
            row = {
                **variant, "terminal_maps": len(common), "score": None, "gain": None,
                "belief": _screen_belief_report(result),
            }
            report["variants"].append(row)
            if len(common) >= minimum:
                eligible.append((row, scores, snapshot, metrics))
            if observe is not None:
                observe(row, scores, incumbent_scores)
    finally:
        apply_head(incumbent)

    if not eligible:
        report["reason"] = "no_fit_with_enough_screen_maps" if report["variants"] else "no_fitted_candidate"
        return []
    common_maps = [
        seed for seed in maps if seed in incumbent_scores and all(seed in scores for _, scores, _, _ in eligible)
    ]
    report["common_terminal_maps"] = common_maps
    if len(common_maps) < minimum:
        report["reason"] = "insufficient_common_screen_maps"
        return []

    incumbent_score = sum(incumbent_scores[seed] for seed in common_maps) / len(common_maps)
    report["incumbent_score"] = incumbent_score
    for row, scores, _, _ in eligible:
        row["score"] = sum(scores[seed] for seed in common_maps) / len(common_maps)
        row["gain"] = row["score"] - incumbent_score
        print(f"MCTS candidate {phase} | variant={row['variant']} | maps={len(common_maps)}/{len(maps)} | "
              f"score={row['score']:.4f} | gain={row['gain']:+.4f}", flush=True)
    # In a short screen a tie is common. Prefer changing fewer heads, then
    # the gentler fit, before spending another full arena on the candidate.
    ranked = sorted(
        eligible, key=lambda entry: (entry[0]["gain"], entry[0]["scope"] != "joint", entry[0]["attempt"]),
        reverse=True,
    )
    return [(row, snapshot, metrics) for row, _, snapshot, metrics in ranked]


def _fitted_policy_blocks(fit, fit_options, apply_head, incumbent, count, minimum, joint_scores, blocks):
    """Train successive joint blocks and keep the last non-regressing weights and moments."""
    working = incumbent
    working_scores = optimizer_state = None
    kept_block = 0
    isolated_blocks = {(count + 1) // 2, count}
    for block in range(1, count + 1):
        apply_head(working)
        seed = fit_options["seed"] + block - 1
        trial_optimizer = {}
        row = {"block": block, "from_block": kept_block, "seed": seed, "optimizer_reused": optimizer_state is not None}
        print(f"MCTS block fit | block={block}/{count} | from_block={kept_block} | seed={seed} | "
              f"updates={fit_options['updates']}", flush=True)
        fitted, metrics = fit(dict(
            fit_options, seed=seed, optimizer_state=optimizer_state, optimizer_state_out=trial_optimizer,
        ))
        row["fit"] = metrics
        if fitted is None:
            row.update(action="fit_failed", gain=None)
        else:
            variants = joint_mcts_head_variants(working, fitted) if block in isolated_blocks else (("joint", fitted),)
            for scope, snapshot in variants:
                label = f"block-{block:02d}-{scope}"
                yield {"variant": label, "block": block, "attempt": block, "scope": scope}, snapshot, metrics
            scores, baseline = joint_scores.pop(block)
            previous = baseline if working_scores is None else working_scores
            common = previous.keys() & scores.keys() & baseline.keys()
            gain = sum(scores[seed] - previous[seed] for seed in common) / len(common) if len(common) >= minimum else None
            if gain is None:
                action = "rollback_insufficient_maps"
            elif gain < 0:
                action = "rollback_regression"
            else:
                action = "improved" if gain > 0 else "safe_continue"
                working, working_scores, optimizer_state = fitted, scores, trial_optimizer
                kept_block = block
            row.update(action=action, gain=gain, common_maps=len(common))
        blocks.append(row)
        print(f"MCTS block result | block={block}/{count} | action={row['action']} | "
              f"kept_block={kept_block} | gain={row['gain']}", flush=True)


def _select_policy_proposal(fit, fit_options, apply_head, incumbent, play, maps, confirmation_maps, settings, *, joint):
    """Select a proposal and optionally compare its shortlist on a new set of maps."""
    report = {"fit_attempts": [], "selected_variant": None}

    def fitted_variants():
        attempts = settings.policy_fit_attempts
        for attempt in range(1, attempts + 1):
            apply_head(incumbent)
            learning_rate = fit_options["learning_rate"] * 0.5 ** min(attempt - 1, 3)
            seed = fit_options["seed"] + attempt - 1
            print(f"MCTS candidate fit | attempt={attempt}/{attempts} | seed={seed} | lr={learning_rate:g}",
                  flush=True)
            fitted, metrics = fit(dict(fit_options, learning_rate=learning_rate, seed=seed))
            report["fit_attempts"].append({"attempt": attempt, "seed": seed, "learning_rate": learning_rate, **metrics})
            if fitted is None:
                continue
            variants = joint_mcts_head_variants(incumbent, fitted) if joint else (("policy", fitted),)
            for scope, snapshot in variants:
                yield {"variant": f"fit-{attempt:02d}-{scope}", "attempt": attempt, "scope": scope}, snapshot, metrics

    variants = fitted_variants()
    observe = None
    if settings.policy_fit_blocks:
        joint_scores = {}
        report["blocks"] = []

        def observe(row, scores, baseline):
            if row["scope"] == "joint":
                joint_scores[row["block"]] = scores, baseline

        variants = _fitted_policy_blocks(
            fit, fit_options, apply_head, incumbent, settings.policy_fit_blocks, max(2, ceil(0.75 * len(maps))),
            joint_scores, report["blocks"],
        )
    ranked = _screen_policy_variants(variants, apply_head, incumbent, play, maps, report, phase="screen", observe=observe)
    if not ranked:
        return None, {}, report
    if confirmation_maps:
        shortlist = ranked[:settings.candidate_screen_finalists]
        confirmation = {"finalists": [row["variant"] for row, _, _ in shortlist]}
        report["confirmation"] = confirmation
        ranked = _screen_policy_variants(
            shortlist, apply_head, incumbent, play, confirmation_maps, confirmation, phase="confirm",
        )
        if not ranked:
            report["reason"] = f"candidate_confirmation_{confirmation['reason']}"
            return None, {}, report
    selected, snapshot, metrics = ranked[0]
    report.update(selected_variant=selected["variant"], selected_gain=selected["gain"], reason="selected")
    print(f"MCTS candidate selected | variant={selected['variant']} | score={selected['score']:.4f} | "
          f"gain={selected['gain']:+.4f}", flush=True)
    return snapshot, metrics, report


def run_mcts_policy_round(
    candidate, opponent, training, mcts, settings, *, evaluation_seed,
    seed_ledger, run_directory, replay_directory, replay_identity, pool_options, checkpoint_path, proposal=None,
):
    """Keep profitable search targets and evaluate the fitted policy on fresh maps."""
    if candidate is opponent or len(training.player_tribes) != 2:
        raise ValueError("native policy training requires a distinct frozen opponent and two players")
    if mcts.simulations < 2:
        raise ValueError("native policy training requires a search budget that can visit an action")
    verified_turn_reply = pool_options.get("verified_turn_reply")
    joint = verified_turn_reply is not None
    if settings.completed_plan_targets and not joint:
        raise ValueError("completed policy plan targets require verified turn search")
    if settings.adaptive_rollouts_enabled and not joint:
        raise ValueError("adaptive rollout repeats require three-turn training")
    if settings.policy_fit_blocks and (not joint or proposal is not None):
        raise ValueError("policy fit blocks require three-turn training")
    if verified_turn_reply is not None and (mcts.simulations, mcts.particles, settings.hypotheses) != (64, 2, 2):
        raise ValueError("three-turn policy training requires 64 simulations, two particles and two hypotheses")
    hypotheses = min(settings.hypotheses, max(1, mcts.particles), mcts.simulations // 2)
    if settings.minimum_paired_repeats > hypotheses * settings.rollout_repeats:
        raise ValueError("native search and rollout budgets cannot meet the paired repeat threshold")
    replay_directory.mkdir(parents=True, exist_ok=True)
    if seed_ledger.parent != replay_directory:
        raise ValueError("policy replay and map ledger must share a directory")
    if proposal is not None and not settings.replay_only:
        raise ValueError("a saved policy proposal requires replay-only mode")
    if proposal is not None and settings.screen_only:
        raise ValueError("screen-only mode requires fitting new candidates")
    if proposal is not None and settings.arena_on_positive_screen:
        raise ValueError("an arena after a positive screen requires fitting new candidates")
    if settings.replay_only and not seed_ledger.is_file():
        raise FileNotFoundError(f"replay-only mode requires the existing map ledger at {seed_ledger}")
    if proposal is not None:
        _check_proposal(candidate, proposal, joint)
    identity_data = {**replay_identity, "candidate": model_fingerprint(candidate)}
    if verified_turn_reply is not None:
        identity_data["verified_turn_reply"] = verified_turn_reply.replay_options()
    if settings.completed_plan_targets:
        identity_data["policy_target_source"] = "completed_turn_plans"
    identity = _fingerprint(identity_data)
    collection_maps, screen_maps, confirmation_maps, arena_maps = _reserve_maps(
        seed_ledger, training.seed, evaluation_seed, settings,
        screen_candidates=proposal is None and settings.screens_candidates,
    )
    report = {
        "run_directory": str(run_directory), "policy_accepted": False, "policy_checkpoint": None,
        "collection_maps": list(collection_maps), "arena_maps": list(arena_maps),
        "replay_database": str(seed_ledger),
        "mode": "three_turn" if verified_turn_reply is not None else "native_mcts",
        "training_heads": ["policy", "value", "belief"] if joint else ["policy"],
        "arena_max_moves": settings.arena_max_moves or training.max_moves,
        "policy_target_source": identity_data.get("policy_target_source", "first_actions"),
    }
    if joint:
        report["verified_turn_reply"] = asdict(verified_turn_reply)
        original = joint_mcts_head_state(candidate)

        def apply_head(snapshot):
            load_joint_mcts_head_state(candidate, snapshot)
    else:
        original = deepcopy(candidate.shared_action_policy.state_dict())
        apply_head = candidate.shared_action_policy.load_state_dict
    raw_options = dict(pool_options)
    raw_options.pop("verified_turn_reply", None)

    def play(label, search, maps):
        evaluation = replace(training, seed=maps[0], max_moves=report["arena_max_moves"])
        return run_paired_pool_arm(
            candidate, opponent, evaluation, mcts, maps,
            **{
                **(pool_options if search else raw_options), "model_a_uses_mcts": search, "model_a_label": label,
                "skip_failed_fixed_pairs": search,
            },
        )

    if proposal is None:
        auxiliary = []
        examples, collection = [], {"valid": True, "targets": 0, "target_map_seeds": [], "arena_chunks": []}
        if collection_maps:
            examples, collection = collect_mcts_policy_pairs(
                candidate, opponent, replace(training, seed=collection_maps[0]), mcts, collection_maps,
                settings=settings, pool_options=pool_options,
                **({"auxiliary_out": auxiliary} if joint else {}),
            )
        valid = collection["valid"]
        replay, maps = _policy_replay(
            seed_ledger, identity, examples if valid else [],
            collection["target_map_seeds"] if valid else [], collection_maps,
        )
        report.update(collection=collection, replay_targets=len(replay), replay_maps=sorted(maps))
        if joint:
            report["replay_preferences"] = sum(row.comparison_index is not None for row in replay)
            report["replay_paired_plan_value_worlds"] = sum(
                len(row.value_targets) for row in replay if row.value_targets is not None
            )
            # The collector filters terminal labels by completed pairs and
            # retains failed training roots with belief supervision only.
            auxiliary = joint_aux_replay(seed_ledger, identity, auxiliary, collection_maps)
            report["auxiliary_replay_targets"] = len(auxiliary)
            report["auxiliary_terminal_value_targets"] = sum(row.value_loss_weight > 0 for row in auxiliary)
            report["auxiliary_hidden_belief_targets"] = sum(bool(row.hidden_mask.any()) for row in auxiliary)
            report["auxiliary_engine_action_constraint_targets"] = sum(
                bool(getattr(row, "engine_action_constraint_priority", False)) for row in auxiliary
            )
        print(f"native policy collection | new={len(examples)} | replay={len(replay)} | maps={len(maps)}", flush=True)
        if settings.completed_plan_targets:
            print(
                f"MCTS completed plans | new={len(examples)} | "
                f"new_value_pairs={collection.get('paired_plan_value_worlds', 0)} | "
                f"replay_value_pairs={report['replay_paired_plan_value_worlds']}", flush=True,
            )
        if len(replay) < settings.minimum_positive_positions or len(maps) < 2:
            report["reason"] = "insufficient_verified_moves" if valid else "collection_invalid"
            return report
        fit_options = dict(
            updates=settings.policy_updates, batch_size=training.batch_size,
            learning_rate=settings.policy_learning_rate, seed=collection_maps[0] if collection_maps else training.seed,
            anchor_weight=settings.policy_anchor_weight,
        )

        def fit(options):
            if joint:
                return fit_joint_mcts_heads(candidate, replay, auxiliary, training, **options)
            return fit_turn_plan_policy(candidate, replay, **options)

        if screen_maps:
            head, metrics, selection = _select_policy_proposal(
                fit, fit_options, apply_head, original, play, screen_maps, confirmation_maps, settings, joint=joint,
            )
            report["candidate_selection"] = selection
            if head is None:
                report["reason"] = selection["reason"]
                return report
        else:
            head, metrics = fit(fit_options)
        report["policy_fit"] = metrics
        if head is None:
            report["reason"] = metrics["reason"]
            return report
    else:
        head = joint_mcts_head_state(proposal) if joint else proposal.shared_action_policy.state_dict()

    keep = False
    try:
        if proposal is None:
            proposal_path = run_directory / "proposal.pt"
            apply_head(head)
            save_model(proposal_path, candidate, candidate.config)
            report["proposal_checkpoint"] = str(proposal_path)
            print(f"MCTS proposal saved | {proposal_path}", flush=True)
            apply_head(original)
        if settings.screen_only:
            report["reason"] = "candidate_screen_complete"
            return report
        if settings.arena_on_positive_screen:
            gain = report["candidate_selection"]["selected_gain"]
            if gain <= 0.0:
                report["reason"] = "candidate_confirmation_no_positive_gain"
                print(f"MCTS policy arena skipped | confirmation_gain={gain:+.4f}", flush=True)
                return report
            arena_maps = _reserve_map_schedules(
                seed_ledger, [("mcts_policy_arena", evaluation_seed, settings.arena_maps)],
            )["mcts_policy_arena"]
            report["arena_maps"] = list(arena_maps)
            print(f"MCTS policy arena started | confirmation_gain={gain:+.4f} | maps={len(arena_maps)} | "
                  f"games_per_variant={2 * len(arena_maps)}", flush=True)
        arms = {"old_raw": play("incumbent raw", False, arena_maps), "old_mcts": play("incumbent MCTS", True, arena_maps)}
        apply_head(head)
        arms["new_raw"] = play("fitted raw", False, arena_maps)
        arms["new_mcts"] = play("fitted MCTS", True, arena_maps)
        arena = _policy_arena(arms, arena_maps, settings)
        report["policy_arena"] = arena
        if arena["passed"]:
            save_model(checkpoint_path, candidate, candidate.config)
            report.update(policy_accepted=True, policy_checkpoint=str(checkpoint_path), reason="arena_passed")
            keep = True
        else:
            report["reason"] = "gameplay_gain_not_confirmed" if arena["valid"] else "arena_invalid"
    finally:
        if not keep:
            apply_head(original)
    return report


def _check_proposal(candidate, proposal, joint):
    """Recheck only proposals whose weights outside the fitted heads match."""
    original, proposed = candidate.state_dict(), proposal.state_dict()
    trained = (
        joint_mcts_head_state(candidate).keys() if joint else
        {f"shared_action_policy.{name}" for name in candidate.shared_action_policy.state_dict()}
    )
    if candidate.config != proposal.config or original.keys() != proposed.keys() or any(
        not torch.equal(original[name], proposed[name].to(original[name].device))
        for name in original.keys() - trained
    ):
        raise ValueError("proposal does not match the incumbent outside the trained heads")
