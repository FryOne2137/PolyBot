"""Collect, fit and admit improvements to the full-turn planner."""

from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import closing
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import sqlite3
from uuid import uuid4

import numpy as np

from ..evaluation.mcts_benchmark import paired_search_gain, run_paired_pool_arm
from ..infrastructure.model_io import save_model
from .flat_experiments import model_fingerprint
from .mcts_value_replay import value_replay_identity
from .mcts_value_stage import _fingerprint, _fresh_map_seed, _frozen_fingerprint
from .mcts_value_stage_arena import _paired_comparison, evaluate_gameplay_value_stage
from .turn_plan_followup_fit import fit_turn_plan_followup_value
from .turn_plan_policy import encode_policy_target, fit_turn_plan_policy
from .turn_plan_value import (
    THIRD_TURN_REPLAY_SOURCE,
    fit_turn_plan_value,
    label_turn_plan_pairs,
    load_turn_plan_replay,
    save_turn_plan_replay,
)


@dataclass(frozen=True)
class TurnPlanCurriculum:
    collection_maps: int = 12
    selection_maps: int = 6
    arena_maps: int = 12
    minimum_arena_maps: int = 8
    pairs_per_game: int = 3
    rollout_repeats: int = 3
    rollout_max_actions: int = 640
    rollout_temperature: float = 0.5
    minimum_informative_pairs: int = 6
    minimum_gain: float = 0.02
    policy_updates: int = 0
    diagnostic_maps: int = 0
    native_transfer_maps: int = 0

    def __post_init__(self):
        if min(self.collection_maps, self.selection_maps, self.minimum_arena_maps) < 2:
            raise ValueError("turn plan collection, selection and admission require paired maps")
        if self.minimum_arena_maps > self.arena_maps:
            raise ValueError("minimum arena maps cannot exceed the scheduled arena")
        if min(self.pairs_per_game, self.rollout_repeats, self.rollout_max_actions,
               self.minimum_informative_pairs) < 1:
            raise ValueError("turn plan label and rollout budgets must be positive")
        if not np.isfinite(self.rollout_temperature) or self.rollout_temperature <= 0:
            raise ValueError("paired continuation temperature must be finite and positive")
        if self.policy_updates < 0 or not 0 <= self.minimum_gain < 1:
            raise ValueError("invalid policy update budget or admission margin")
        if self.diagnostic_maps < 0:
            raise ValueError("turn plan diagnostic map count must be nonnegative")
        if self.native_transfer_maps and self.native_transfer_maps < 2:
            raise ValueError("native MCTS transfer needs at least two paired maps")


def _allocate_schedules(database_path, seed, evaluation_seed, settings):
    # Reserve maps before playing. This also coordinates independent runs
    # using the same replay directory, including runs with a different policy.
    with closing(sqlite3.connect(database_path, timeout=30)) as database, database:
        database.execute("CREATE TABLE IF NOT EXISTS maps (seed INTEGER PRIMARY KEY, split TEXT NOT NULL)")
        database.execute("BEGIN IMMEDIATE")
        history = dict(database.execute("SELECT seed, split FROM maps"))
        schedules = {}
        blocks = [
            ("train", seed, settings.collection_maps),
            ("selection", evaluation_seed, settings.selection_maps),
            ("value_arena", evaluation_seed + 50_000_017, settings.arena_maps),
        ]
        if settings.policy_updates:
            blocks.extend([
                ("policy_data", seed + 75_000_021, settings.collection_maps),
                ("policy_arena", evaluation_seed + 150_000_023, settings.arena_maps),
            ])
        if settings.diagnostic_maps:
            blocks.append(("diagnostics", evaluation_seed + 250_000_029, settings.diagnostic_maps))
        if settings.native_transfer_maps:
            blocks.append(("native_transfer", evaluation_seed + 350_000_033, settings.native_transfer_maps))
        for split, preferred, count in blocks:
            first = _fresh_map_seed(preferred, 2 * count, history.keys())
            maps = tuple(range(first, first + count))
            schedules[split] = maps
            database.executemany("INSERT INTO maps VALUES (?, ?)", ((item, split) for item in maps))
            history.update(dict.fromkeys(maps, split))
    held_out = tuple(seed for seed, split in history.items()
                     if split in {"selection", "value_arena", "policy_arena", "diagnostics", "native_transfer"})
    outside_selection = tuple(seed for seed, split in history.items() if split != "selection")
    return schedules, held_out, outside_selection


def _play(candidate, opponent, training, mcts, maps, pool_options, label, *, plan=None, **callbacks):
    return run_paired_pool_arm(
        candidate, opponent, replace(training, seed=int(maps[0])), mcts, maps,
        model_a_uses_mcts=False, model_a_label=label,
        **pool_options, **({"turn_plan": plan} if plan is not None else {}), **callbacks,
    )


def _admission(maps, arms, comparisons, settings, seed):
    checks = {}
    terminal_maps = 0
    valid = True
    for candidate, control in comparisons:
        baseline, baseline_games = arms[control]
        proposed, proposed_games = arms[candidate]
        extra = tuple(arm for name, arm in arms.items() if name not in {candidate, control})
        paired = paired_search_gain(
            maps, baseline, proposed, baseline_games, proposed_games,
            baseline_name=control, candidate_name=candidate, required_arms=extra,
        )
        terminal_maps = paired["terminal_paired_maps"]
        usable = paired["valid"] and terminal_maps >= settings.minimum_arena_maps and terminal_maps >= 0.9 * len(maps)
        terminal_seeds = set(paired.get("terminal_map_seeds", (
            row["map_seed"] for row in paired["paired_maps"] if not row["truncated_games"]
        )))
        differences = np.asarray([row["gain"] for row in paired["paired_maps"] if row["map_seed"] in terminal_seeds])
        comparison = _paired_comparison(differences, minimum_gain=settings.minimum_gain, confidence=0.95, seed=seed)
        checks[f"{candidate}_vs_{control}"] = {**comparison, "passed": usable and comparison["passed"]}
        valid &= usable
    return {
        "valid": valid, "passed": valid and all(check["passed"] for check in checks.values()),
        "terminal_maps": terminal_maps, "comparisons": checks,
        "arms": {name: data[0] for name, data in arms.items()},
    }


def _collect_pairs(candidate, opponent, training, mcts, plan, maps, settings, pool_options, label):
    rng = np.random.default_rng(maps[0])
    captured = defaultdict(list)
    seen = Counter()

    def retain(key, context, pair):
        seen[key] += 1
        sample = captured[key]
        if len(sample) < settings.pairs_per_game:
            sample.append((context, pair))
            return
        index = int(rng.integers(seen[key]))
        if index < len(sample):
            sample[index] = (context, pair)

    def capture(context, pair):
        key = (int(context["map_seed"]), int(context["seat"]))
        retain((2, *key), context, pair)
        if plan.third_turn_max_actions and pair.followup is not None:
            retain((3, *key), context, pair.followup)

    evaluation, _ = _play(
        candidate, opponent, training, mcts, maps, pool_options, label,
        plan=plan, plan_pair_callback=capture,
    )
    if not evaluation["valid"]:
        return [], {"evaluation": evaluation, "reason": "invalid_collection"}
    after_reply, after_followup = [], []
    for (horizon, seed, seat), sample in captured.items():
        if horizon != 2:
            continue
        followups = captured.get((3, seed, seat), ())
        # Share the game budget across horizons, prioritizing the less common
        # full follow-ups while retaining a post-reply example when possible.
        budget = settings.pairs_per_game
        followup_count = min(len(followups), max(1, budget - 1))
        reply_count = min(len(sample), budget - followup_count)
        after_reply.extend(sample[:reply_count])
        after_followup.extend(followups[:budget - reply_count])
    rollout_options = {
        "visible_action_history": pool_options["visible_action_history"], "repeats": settings.rollout_repeats,
        "temperature": settings.rollout_temperature, "max_actions": settings.rollout_max_actions,
        "batch_size": max(2, pool_options["max_envs"]),
    }
    label_training = replace(training, seed=int(maps[0]))
    rows, labels = label_turn_plan_pairs(
        candidate, opponent, after_reply, label_training, **rollout_options,
    )
    report = {"evaluation": evaluation, "labels": labels}
    if plan.third_turn_max_actions:
        followup_rows, report["followup_labels"] = label_turn_plan_pairs(
            candidate, opponent, after_followup, label_training, horizon=3, **rollout_options,
        )
        rows.extend(followup_rows)
    return rows, report


def _update_replay(database_path, replay_path, identity, rows, maps, reserved, capacity):
    # Serialize read/append/write for the shared replay. A rejected or
    # interrupted fit can still use the labels in the next round.
    with closing(sqlite3.connect(database_path, timeout=30)) as database, database:
        database.execute("BEGIN IMMEDIATE")
        save_turn_plan_replay(
            replay_path, rows, identity=identity, capacity=capacity,
            attempted_map_seeds=maps, reserved_map_seeds=reserved,
        )
        return load_turn_plan_replay(replay_path, identity=identity, reserved_map_seeds=reserved, capacity=capacity)


def run_turn_plan_round(
    candidate, opponent, training, mcts, plan, settings, value_settings, *,
    evaluation_seed, replay_directory, checkpoint_dir, checkpoint_prefix, pool_options, run,
):
    """Keep the incumbent in memory and on disk until a held-out arena passes."""
    if len(training.player_tribes) != 2 or not 0 < plan.value_scale <= 1:
        raise ValueError("turn plan fitting needs two players and a positive benchmark value scale")
    replay_directory = Path(replay_directory)
    replay_directory.mkdir(parents=True, exist_ok=True)
    database_path = replay_directory / "maps.sqlite"
    schedules, reserved, outside_selection = _allocate_schedules(database_path, training.seed, evaluation_seed, settings)
    planner_identity = asdict(plan)
    # Post-reply labels use the same features and frozen continuation policies
    # when follow-ups are enabled. Keep the existing replay identity for them.
    del planner_identity["third_turn_max_actions"], planner_identity["third_turn_value_gap"]
    identity = {
        **value_replay_identity(candidate, training, visible_action_history=pool_options["visible_action_history"]),
        "feature_source": "detached_after_opponent_turn",
        "phase_definition": "root_turn_0_to_19_20_to_59_60_plus",
        "frozen_candidate": _frozen_fingerprint(candidate),
        "opponent": model_fingerprint(opponent, policy_only=True),
        "planner": planner_identity, "repeats": settings.rollout_repeats,
        "rollout_actions": settings.rollout_max_actions, "rollout_temperature": settings.rollout_temperature,
        "belief_temperature": mcts.belief_particle_temperature, "belief_retries": pool_options["belief_retries"],
    }
    replay_path = replay_directory / f"pairs-{_fingerprint(identity)[:16]}.npz"
    selection_identity = {**identity, "split": "selection"}
    selection_path = replay_directory / f"selection-{_fingerprint(selection_identity)[:16]}.npz"
    followup_artifacts = {}
    if plan.third_turn_max_actions:
        followup_identity = {**identity, "feature_source": THIRD_TURN_REPLAY_SOURCE, "planner": asdict(plan)}
        followup_selection_identity = {**followup_identity, "split": "selection"}
        followup_replay_path = replay_directory / f"pairs-followup-{_fingerprint(followup_identity)[:16]}.npz"
        followup_selection_path = replay_directory / f"selection-followup-{_fingerprint(followup_selection_identity)[:16]}.npz"
        followup_artifacts = {
            "followup_replay_identity": followup_identity, "followup_replay_path": followup_replay_path,
            "followup_selection_path": followup_selection_path,
        }
    run.write_config(training=training, plan=plan, settings=settings, value=value_settings,
                     maps=schedules, replay_identity=identity, replay_path=replay_path, selection_path=selection_path,
                     **followup_artifacts)
    candidate.eval()
    opponent.eval()
    training_rows, collection = _collect_pairs(
        candidate, opponent, training, mcts, plan, schedules["train"], settings, pool_options, "value training plans",
    )
    replay = _update_replay(
        database_path, replay_path, identity, [row for row in training_rows if row.to_root_sign == 1],
        schedules["train"], reserved, value_settings.value_capacity,
    )
    selection_rows, validation = _collect_pairs(
        candidate, opponent, training, mcts, plan, schedules["selection"], settings, pool_options, "value selection plans",
    )
    selection = _update_replay(
        database_path, selection_path, selection_identity, [row for row in selection_rows if row.to_root_sign == 1],
        schedules["selection"],
        outside_selection, value_settings.value_capacity,
    )
    fit_options = {"seed": training.seed, "minimum_informative_pairs": settings.minimum_informative_pairs}
    followup_counts = {}
    if plan.third_turn_max_actions:
        followup_replay = _update_replay(
            database_path, followup_replay_path, followup_identity, [row for row in training_rows if row.to_root_sign == -1],
            schedules["train"], reserved, value_settings.value_capacity,
        )
        followup_selection = _update_replay(
            database_path, followup_selection_path, followup_selection_identity,
            [row for row in selection_rows if row.to_root_sign == -1], schedules["selection"],
            outside_selection, value_settings.value_capacity,
        )
        candidate_head, fit = fit_turn_plan_followup_value(
            candidate, replay, selection, followup_replay, followup_selection, value_settings, **fit_options,
        )
        followup_counts = {"followup_replay_pairs": len(followup_replay) // 2,
                           "followup_selection_pairs": len(followup_selection) // 2}
    else:
        candidate_head, fit = fit_turn_plan_value(candidate, replay, selection, value_settings, **fit_options)
    report = {
        "maps": schedules, "collection": collection, "selection": validation,
        "replay_pairs": len(replay) // 2, "selection_pairs": len(selection) // 2,
        "replay_path": replay_path, "selection_path": selection_path,
        "value_fit": fit, "value_accepted": False, "policy_accepted": False,
        "value_checkpoint": None, "policy_checkpoint": None,
        **followup_artifacts, **followup_counts,
    }
    if settings.native_transfer_maps:
        report["native_value_transfer"] = {"accepted": False, "reason": "waiting_for_value_admission"}
    run.event("turn_plan_value_fit", **fit)
    if candidate_head is None and not settings.policy_updates:
        return report

    arena = schedules["value_arena"]
    arms = {
        "raw": _play(candidate, opponent, training, mcts, arena, pool_options, "raw control"),
        "old": _play(candidate, opponent, training, mcts, arena, pool_options, "incumbent turn plans", plan=plan),
    }
    teacher_verified = _admission(arena, arms, (("old", "raw"),), settings, evaluation_seed)
    report["incumbent_arena"] = teacher_verified
    if candidate_head is not None:
        arms["zero"] = _play(candidate, opponent, training, mcts, arena, pool_options, "terminal-only plans",
                             plan=replace(plan, value_scale=0.0))
        original = deepcopy(candidate.value_head.state_dict())
        keep = False
        try:
            candidate.value_head.load_state_dict(candidate_head)
            arms["new"] = _play(candidate, opponent, training, mcts, arena, pool_options, "fitted turn plans", plan=plan)
            admission = _admission(arena, arms, (("new", "raw"), ("new", "old"), ("new", "zero")), settings, evaluation_seed)
            report["value_arena"] = admission
            if admission["passed"]:
                path = checkpoint_dir / f"{checkpoint_prefix}-value-{uuid4().hex[:12]}.pt"
                save_model(path, candidate, candidate.config)
                report.update(value_accepted=True, value_checkpoint=path)
                keep = True
        finally:
            if not keep:
                candidate.value_head.load_state_dict(original)
        if keep and settings.native_transfer_maps:
            maps = schedules["native_transfer"]
            try:
                transfer = evaluate_gameplay_value_stage(
                    candidate, opponent, replace(training, seed=maps[0]), replace(mcts, simulations=32, particles=4), maps,
                    old_head=original, new_head=candidate_head, leaf_value_scale=plan.value_scale,
                    opponent_value_scale=plan.value_scale, min_paired_maps=min(len(maps), settings.minimum_arena_maps),
                    min_gain=settings.minimum_gain, **{**pool_options, "belief_action_mode": "root_shield"},
                )
            except (RuntimeError, ValueError) as error:
                transfer = {"accepted": False, "reason": "native_transfer_failed", "error": str(error)}
            transfer["value_checkpoint"] = str(report["value_checkpoint"])
            report["native_value_transfer"] = transfer
            run.event("turn_plan_native_value_transfer", accepted=transfer["accepted"], reason=transfer["reason"])

    if settings.policy_updates and (report["value_accepted"] or teacher_verified["passed"]):
        _distil(candidate, opponent, training, mcts, plan, settings, value_settings,
                schedules, pool_options, checkpoint_dir, checkpoint_prefix, report)
    return report


def _distil(candidate, opponent, training, mcts, plan, settings, value_settings, maps,
            pool_options, checkpoint_dir, checkpoint_prefix, report):
    examples = []
    counts = Counter()

    def capture(context, packet, row, action_id):
        key = (int(context["map_seed"]), int(context["seat"]))
        if counts[key] < settings.pairs_per_game:
            examples.append(encode_policy_target(candidate, training, packet, row, action_id))
            counts[key] += 1

    evaluation, _ = _play(candidate, opponent, training, mcts, maps["policy_data"], pool_options,
                          "policy teacher", plan=plan, plan_move_callback=capture)
    report["policy_collection"] = {"evaluation": evaluation, "targets": len(examples), "maps": len({key[0] for key in counts})}
    if not evaluation["valid"] or len({key[0] for key in counts}) < 2:
        return
    head, report["policy_fit"] = fit_turn_plan_policy(
        candidate, examples, updates=settings.policy_updates, batch_size=value_settings.value_batch_size,
        learning_rate=value_settings.value_learning_rate, seed=training.seed,
    )
    if head is None:
        return
    arena = maps["policy_arena"]
    arms = {
        "old_raw": _play(candidate, opponent, training, mcts, arena, pool_options, "incumbent raw policy"),
        "old_plan": _play(candidate, opponent, training, mcts, arena, pool_options, "incumbent plan policy", plan=plan),
    }
    original = deepcopy(candidate.shared_action_policy.state_dict())
    keep = False
    try:
        candidate.shared_action_policy.load_state_dict(head)
        arms["new_raw"] = _play(candidate, opponent, training, mcts, arena, pool_options, "distilled raw policy")
        arms["new_plan"] = _play(candidate, opponent, training, mcts, arena, pool_options, "distilled plan policy", plan=plan)
        admission = _admission(arena, arms, (("new_raw", "old_raw"), ("new_plan", "old_plan")), settings, arena[0])
        report["policy_arena"] = admission
        if admission["passed"]:
            path = checkpoint_dir / f"{checkpoint_prefix}-policy-{uuid4().hex[:12]}.pt"
            save_model(path, candidate, candidate.config)
            report.update(policy_accepted=True, policy_checkpoint=path)
            keep = True
    finally:
        if not keep:
            candidate.shared_action_policy.load_state_dict(original)
