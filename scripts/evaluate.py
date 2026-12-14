"""Evaluate one checkpoint against random play or a second checkpoint."""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path

from _bootstrap import add_local_source_root

add_local_source_root()

from polybot.config import MCTSConfig
from polybot.evaluation.matches import evaluate_direct_matches, evaluate_matches
from polybot.infrastructure.device import select_device
from polybot.infrastructure.model_io import load_model
from polybot.training.cli import (
    add_environment_options, add_turn_plan_diagnostic_options, add_turn_plan_options, print_summary,
    training_config_from_args, turn_plan_config_from_args, turn_plan_diagnostic_options_from_args,
)
from polybot.training.routed_self_play_pool import evaluate_matches_pool
from polybot.training.run_artifacts import _jsonable


def _map_seed_group(value: str) -> tuple[int, ...]:
    try:
        seeds = tuple(int(seed) for seed in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected comma-separated integer map seeds") from error
    if any(not 1 <= seed <= 2**31 - 1 for seed in seeds):
        raise argparse.ArgumentTypeError("map seeds must be in [1, 2**31 - 1]")
    return seeds


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint or collect diagnostic MCTS positions")
    add_environment_options(parser)
    parser.add_argument("--model-a", type=Path, required=True)
    parser.add_argument("--model-b", type=Path, help="optional MCTS opponent; default is random")
    parser.add_argument(
        "--mode",
        choices=(
            "mcts", "flat", "mcts-vs-raw", "mcts-budget", "mcts-turn-reply", "turn-plan", "turn-plan-diagnostics", "mcts-diagnostics",
            "mcts-value-ablation", "mcts-value-diagnostics", "mcts-first-divergence", "mcts-value-matrix",
            "mcts-branch-agreement", "mcts-value-regression", "mcts-value-disagreements",
        ),
        default="mcts",
        help="Evaluate search, raw policy, or diagnostics. mcts-budget compares 32/4, 32/2 and 64/4 against raw.",
    )
    parser.add_argument("--games", type=int, default=10, help="Game count outside mcts-value-matrix")
    parser.add_argument(
        "--map-seeds", type=_map_seed_group,
        help="Distinct maps for paired search benchmarks, played in both seats",
    )
    parser.add_argument("--json-out", type=Path, help="Also write the evaluation report as JSON")
    parser.add_argument(
        "--require-native-actor-search", action="store_true",
        help="Require the PolyEnv build with masked actor-only search and public checked stepping",
    )
    parser.add_argument("--branch-pairs", type=Path, help="Saved train_value.py pair JSONL for mcts-branch-agreement")
    parser.add_argument("--branch-positions", type=int, default=6, help="Maximum branch pairs to collect or replay")
    parser.add_argument("--disagreement-output", type=Path, help="New output directory for mcts-value-disagreements")
    parser.add_argument("--old-value-model", type=Path, help="Checkpoint before fitting value, for mcts-value-regression")
    parser.add_argument(
        "--branch-rollouts", type=int,
        help="Number of paired continuations per branch for branch diagnostics",
    )
    parser.add_argument(
        "--branch-rollout-temperature", type=float,
        help="Raw action temperature in paired branch rollouts (default: 0.5)",
    )
    parser.add_argument(
        "--map-seed-group", type=_map_seed_group, action="append", metavar="SEED[,SEED...]",
        help="In mcts-value-matrix, play both sides per map; repeat for separate evaluation seed resets",
    )
    parser.add_argument(
        "--positions-per-game", type=int, default=4,
        help="Maximum diagnostic positions per game (disagreements in mcts-diagnostics, raw turns in mcts-value-diagnostics)",
    )
    parser.add_argument(
        "--play-disagreement-games", action="store_true",
        help="In mcts-value-diagnostics, play both actions on the real map and finish with raw policies",
    )
    parser.add_argument(
        "--continuation-value-scale", type=float, choices=(0.0, 1.0),
        help="Common MCTS leaf value scale for both continuations in mcts-first-divergence (default: 1)",
    )
    parser.add_argument("--simulations", type=int, default=32, help="MCTS simulations outside mcts-budget")
    parser.add_argument("--particles", type=int, default=2, help="Belief particles outside mcts-budget")
    parser.add_argument(
        "--belief-particle-temperature", type=float,
        help="Belief sampling temperature (default: 0.15 for turn planning and mcts-budget, 0 otherwise)",
    )
    parser.add_argument(
        "--leaf-value-scale", type=float, default=1.0,
        help="Candidate leaf value scale in paired search benchmarks, or both players' scale in mcts-budget",
    )
    parser.add_argument(
        "--opponent-leaf-value-scale", type=float,
        help="Simulated opponent leaf value scale in paired search benchmarks (default: 1, or shared in mcts-budget)",
    )
    parser.add_argument(
        "--belief-action-mode", choices=("strict", "root_shield"),
        help="Belief action validation in paired search benchmarks (default: strict)",
    )
    turn_reply_options = parser.add_argument_group("mcts-turn-reply options")
    turn_reply_options.add_argument(
        "--turn-reply-include-raw", action="store_true", help="Include raw policy on the same maps and seats",
    )
    turn_reply_options.add_argument(
        "--turn-reply-value-scale", type=float,
        help="Scale for neural value after simulated turns, separate from tree leaves (default: 1)",
    )
    turn_reply_options.add_argument(
        "--turn-reply-particles", type=int, default=1, help="Shared belief particles per comparison (default: 1)",
    )
    turn_reply_options.add_argument(
        "--turn-reply-max-actions", type=int, default=24, help="Action limit per simulated branch (default: 24)",
    )
    turn_reply_options.add_argument(
        "--turn-reply-turn-interval", type=int, default=3,
        help="Minimum number of candidate turns between turn-reply comparisons (default: 3)",
    )
    turn_reply_options.add_argument(
        "--turn-reply-visit-gap", type=float, default=0.25,
        help="Maximum normalized visit gap between the two candidates (default: 0.25)",
    )
    turn_reply_options.add_argument(
        "--turn-reply-min-value-gain", type=float, default=0.05,
        help="Required value gain for changing the MCTS move (default: 0.05)",
    )
    turn_reply_options.add_argument(
        "--turn-reply-third-turn-max-actions", type=int, default=0,
        help="Action limit per branch in the third simulated turn. "
             "A positive limit adds a benchmark arm with the third turn (default: 0)",
    )
    turn_reply_options.add_argument(
        "--turn-reply-third-turn-value-gap", type=float, default=0.15,
        help="Maximum absolute two-turn value gap that permits a third turn (default: 0.15)",
    )
    turn_reply_options.add_argument(
        "--turn-reply-third-turn-min-interval", type=int, default=6,
        help="Minimum number of candidate turns between third-turn attempts (default: 6)",
    )
    add_turn_plan_options(parser, third_turn=True)
    add_turn_plan_diagnostic_options(parser)
    parser.add_argument("--inference-batch-size", type=int, default=32)
    parser.add_argument(
        "--mcts-threads", type=int,
        help="Persistent native worker threads (SelfPlayPool for model-vs-model)",
    )
    parser.add_argument("--mcts-max-actions", type=int, default=1024)
    parser.add_argument(
        "--mcts-top-actions", type=int, default=0,
        help="PolyBot-only candidate-prior experiment; applies to both neural players.",
    )
    parser.add_argument("--mcts-random-actions", type=int, default=0)
    parser.add_argument("--mcts-min-prior-mass", type=float, default=0.0)
    parser.add_argument(
        "--model-b-mcts-top-actions", type=int,
        help="Override model B only; use 0 to compare filtered A against full-search B.",
    )
    parser.add_argument("--model-b-mcts-random-actions", type=int)
    parser.add_argument("--num-envs", type=int, default=128, help="Maximum parallel model-vs-model games")
    parser.add_argument("--max-pending-leaves", type=int, default=4)
    parser.add_argument("--visible-action-history", type=int, default=32)
    parser.add_argument("--belief-retries", type=int, default=4)
    parser.add_argument("--belief-recovery-cycles", type=int, default=2)
    parser.add_argument(
        "--strategic-prior-weight", type=float, default=0.0,
        help="Keep at 0.0 for a pure checkpoint comparison; nonzero values evaluate a hand-written curriculum.",
    )
    parser.add_argument(
        "--teacher-prior-weight", type=float, default=0.0,
        help="Set to a nonzero value only when evaluating the anchored search policy.",
    )
    args = parser.parse_args()
    mcts_budget_mode = args.mode == "mcts-budget"
    turn_reply_mode = args.mode == "mcts-turn-reply"
    turn_plan_diagnostic_mode = args.mode == "turn-plan-diagnostics"
    turn_plan_mode = args.mode == "turn-plan" or turn_plan_diagnostic_mode
    paired_search_mode = mcts_budget_mode or turn_reply_mode or turn_plan_mode or args.mode == "mcts-vs-raw"
    if args.opponent_leaf_value_scale is None:
        args.opponent_leaf_value_scale = args.leaf_value_scale if mcts_budget_mode else 1.0
    if mcts_budget_mode and args.opponent_leaf_value_scale != args.leaf_value_scale:
        parser.error("mcts-budget requires the same leaf value scale for both players")
    if args.turn_plan_third_turn_max_actions and not turn_plan_mode:
        parser.error("--turn-plan-third-turn-max-actions requires a turn-plan mode")
    if turn_plan_diagnostic_mode and args.turn_plan_diagnostic_positions == 0:
        args.turn_plan_diagnostic_positions = 6
    try:
        turn_plan_diagnostics = turn_plan_diagnostic_options_from_args(args)
    except ValueError as error:
        parser.error(str(error))
    if turn_plan_diagnostics is not None and (not turn_plan_mode or args.turn_plan_third_turn_max_actions < 1):
        parser.error("turn-plan diagnostics require a turn-plan mode and a positive --turn-plan-third-turn-max-actions")
    if args.belief_particle_temperature is None:
        args.belief_particle_temperature = 0.15 if (mcts_budget_mode or turn_reply_mode or turn_plan_mode) else 0.0
    if args.require_native_actor_search or mcts_budget_mode or turn_reply_mode or turn_plan_mode:
        from PolyEnv import SelfPlayPool

        if not all(hasattr(SelfPlayPool, name) for name in (
            "submit_actor_beliefs", "clear_actor_search", "step_public_into_checked",
        )):
            parser.error("install the patched PolyEnv described in integrations/README.md")
    if args.map_seeds is not None and not paired_search_mode:
        parser.error("--map-seeds requires a paired search benchmark or turn-plan diagnostics")
    if args.map_seeds and len(set(args.map_seeds)) != len(args.map_seeds):
        parser.error("--map-seeds must be distinct")
    if not paired_search_mode and (args.leaf_value_scale, args.opponent_leaf_value_scale) != (1.0, 1.0):
        parser.error("leaf value scale options require a paired search benchmark")
    if not all(0.0 <= value <= 1.0 for value in (args.leaf_value_scale, args.opponent_leaf_value_scale)):
        parser.error("leaf value scales must be in [0, 1]")
    if args.belief_action_mode is not None and not paired_search_mode:
        parser.error("--belief-action-mode requires a paired search benchmark")
    if (args.turn_reply_include_raw or args.turn_reply_value_scale is not None) and not turn_reply_mode:
        parser.error("raw control and turn-reply value scale options require --mode mcts-turn-reply")
    if args.turn_reply_value_scale is not None and not 0.0 <= args.turn_reply_value_scale <= 1.0:
        parser.error("--turn-reply-value-scale must be in [0, 1]")
    if not math.isfinite(args.belief_particle_temperature) or args.belief_particle_temperature < 0:
        parser.error("--belief-particle-temperature must be finite and nonnegative")
    if args.belief_retries < 0 or args.belief_recovery_cycles < 1:
        parser.error("belief retries must be nonnegative and recovery cycles must be positive")
    if paired_search_mode and args.map_seeds is not None:
        args.games = 2 * len(args.map_seeds)
    if paired_search_mode and (args.games < 2 or args.games % 2):
        parser.error(f"{args.mode} requires --map-seeds or a positive even --games count")
    diagnostic_modes = {"mcts-diagnostics", "mcts-value-diagnostics"}
    if args.mode != "mcts" and args.model_b is None:
        parser.error(f"--mode {args.mode} requires --model-b")
    turn_plan = None
    if turn_plan_mode:
        try:
            turn_plan = turn_plan_config_from_args(args)
        except ValueError as error:
            parser.error(str(error))
    turn_reply = None
    if turn_reply_mode:
        from polybot.planning.turn_reply import TurnReplyConfig

        try:
            turn_reply = TurnReplyConfig(
                particles=args.turn_reply_particles,
                max_rollout_actions=args.turn_reply_max_actions,
                turn_interval=args.turn_reply_turn_interval,
                visit_gap=args.turn_reply_visit_gap,
                min_value_gain=args.turn_reply_min_value_gain,
                third_turn_max_actions=args.turn_reply_third_turn_max_actions,
                third_turn_value_gap=args.turn_reply_third_turn_value_gap,
                third_turn_min_interval=args.turn_reply_third_turn_min_interval,
            )
        except ValueError as error:
            parser.error(str(error))
    if args.mode in diagnostic_modes and args.positions_per_game < 1:
        parser.error("--positions-per-game must be positive")
    if args.play_disagreement_games and args.mode != "mcts-value-diagnostics":
        parser.error("--play-disagreement-games requires --mode mcts-value-diagnostics")
    if args.continuation_value_scale is not None and args.mode != "mcts-first-divergence":
        parser.error("--continuation-value-scale requires --mode mcts-first-divergence")
    if args.mode == "mcts-value-matrix":
        if not args.map_seed_group:
            parser.error("--mode mcts-value-matrix requires --map-seed-group")
        seeds = [seed for group in args.map_seed_group for seed in group]
        if len(set(seeds)) != len(seeds):
            parser.error("each map seed must appear once across --map-seed-group arguments")
    elif args.map_seed_group is not None:
        parser.error("--map-seed-group requires --mode mcts-value-matrix")
    value_regression = args.mode == "mcts-value-regression"
    value_disagreements = args.mode == "mcts-value-disagreements"
    if value_disagreements:
        if args.disagreement_output is None or args.disagreement_output.exists():
            parser.error("mcts-value-disagreements requires a new --disagreement-output directory")
        if (args.games < 2 or args.games % 2 or args.num_envs < 2 or args.positions_per_game < 1
                or args.simulations < 2 or args.particles < 1 or args.max_moves < 1
                or not 1 <= args.max_pending_leaves <= 8 or not 0 <= args.visible_action_history <= 1024
                or args.belief_retries < 0):
            parser.error("require paired games, positive probe/search budgets, and a valid leaf and history configuration")
    elif args.disagreement_output is not None:
        parser.error("--disagreement-output requires --mode mcts-value-disagreements")
    if value_regression:
        if args.old_value_model is None:
            parser.error("mcts-value-regression requires --old-value-model")
        if args.games < 2 or args.games % 2 or args.positions_per_game < 3 or args.num_envs < 3:
            parser.error("mcts-value-regression requires paired games, at least three positions per game and three environments")
        if args.branch_pairs is not None:
            parser.error("--branch-pairs requires --mode mcts-branch-agreement")
    elif args.old_value_model is not None:
        parser.error("--old-value-model requires --mode mcts-value-regression")

    if args.mode == "mcts-branch-agreement":
        if args.branch_pairs is None or not args.branch_pairs.is_file():
            parser.error("--mode mcts-branch-agreement requires an existing --branch-pairs file")
        if args.num_envs < 2:
            parser.error("mcts-branch-agreement requires --num-envs >= 2")
    if args.mode == "mcts-branch-agreement" or value_regression or value_disagreements:
        if args.branch_pairs is not None and args.mode != "mcts-branch-agreement":
            parser.error("--branch-pairs requires --mode mcts-branch-agreement")
        if args.branch_positions < 1:
            parser.error("--branch-positions must be positive")
        if args.branch_rollouts is not None and args.branch_rollouts < 1:
            parser.error("--branch-rollouts must be positive")
        if args.branch_rollout_temperature is not None and (
            (args.branch_rollouts is None and not (value_regression or value_disagreements))
            or not math.isfinite(args.branch_rollout_temperature)
            or args.branch_rollout_temperature <= 0.0
        ):
            parser.error("--branch-rollout-temperature must be finite and positive, and requires rollouts")
    elif any(value is not None for value in (args.branch_pairs, args.branch_rollouts, args.branch_rollout_temperature)):
        parser.error("branch rollout options require a branch diagnostic mode")

    training = training_config_from_args(args)
    if value_disagreements and training.seed + args.games // 2 - 1 >= 2**31:
        parser.error("the full disagreement map schedule must fit in [1, 2**31 - 1]")
    if paired_search_mode and args.map_seeds is None and training.seed + args.games // 2 - 1 >= 2**31:
        parser.error("the full paired map schedule must fit in [1, 2**31 - 1]")
    device = select_device(training.device)
    model_a, _ = load_model(args.model_a, device)
    model_b = load_model(args.model_b, device)[0] if args.model_b is not None else None
    if args.mode == "flat":
        summary = evaluate_direct_matches(
            model_a,
            model_b,
            device,
            training,
            args.games,
            model_a_label=args.model_a.stem,
            model_b_label=args.model_b.stem,
            visible_action_history=args.visible_action_history,
            num_threads=args.mcts_threads,
            max_actions=args.mcts_max_actions,
        )
        _report(summary, args.json_out)
        return
    # Greedy selection makes repeated evaluation on the same seeds comparable.
    mcts = MCTSConfig(
        simulations=args.simulations,
        particles=args.particles,
        temperature=0.0,
        belief_particle_temperature=args.belief_particle_temperature,
        inference_batch_size=args.inference_batch_size,
        native_threads=args.mcts_threads,
        native_max_actions=args.mcts_max_actions,
        search_top_actions=args.mcts_top_actions,
        search_random_actions=args.mcts_random_actions,
        search_min_prior_mass=args.mcts_min_prior_mass,
        strategic_prior_weight=args.strategic_prior_weight,
        teacher_prior_weight=args.teacher_prior_weight,
        capture_city_prior_bonus=args.capture_city_prior_bonus,
        capture_capital_prior_bonus=args.capture_capital_prior_bonus,
        found_city_prior_bonus=args.found_city_prior_bonus,
        attack_prior_bonus=args.attack_prior_bonus,
        end_turn_prior_penalty=args.end_turn_prior_penalty,
    )
    if model_b is None:
        # A random opponent is not a neural agent and retains the small scalar
        # diagnostic path. Checkpoint-vs-checkpoint evaluation uses the fast,
        # routed native pool below.
        summary = evaluate_matches(
            model_a,
            device,
            training,
            mcts,
            args.games,
            None,
            visible_action_history=args.visible_action_history,
        )
    else:
        pool_options = dict(
            num_threads=args.mcts_threads,
            max_pending_leaves=args.max_pending_leaves,
            visible_action_history=args.visible_action_history,
            belief_retries=args.belief_retries,
            max_envs=args.num_envs,
            model_b_search_top_actions=args.model_b_mcts_top_actions,
            model_b_search_random_actions=args.model_b_mcts_random_actions,
            model_a_label=args.model_a.stem,
            model_b_label=args.model_b.stem,
        )
        if args.mode in diagnostic_modes:
            from polybot.evaluation.mcts_diagnostics import (
                evaluate_mcts_diagnostics,
                evaluate_mcts_value_diagnostics,
            )

            diagnose = (
                evaluate_mcts_value_diagnostics if args.mode == "mcts-value-diagnostics"
                else evaluate_mcts_diagnostics
            )
            if args.mode == "mcts-value-diagnostics":
                pool_options["play_disagreement_games"] = args.play_disagreement_games
            summary = diagnose(
                model_a, model_b, training, mcts, args.games,
                positions_per_game=args.positions_per_game, **pool_options,
            )
        elif args.mode == "mcts-first-divergence":
            from polybot.evaluation.mcts_diagnostics import evaluate_mcts_first_divergence

            summary = evaluate_mcts_first_divergence(
                model_a, model_b, training, mcts, args.games,
                continuation_value_scale=(
                    1.0 if args.continuation_value_scale is None else args.continuation_value_scale
                ),
                **pool_options,
            )
        elif args.mode == "mcts-value-matrix":
            from polybot.evaluation.mcts_diagnostics import evaluate_mcts_value_matrix

            summary = evaluate_mcts_value_matrix(
                model_a, model_b, training, mcts, args.map_seed_group, **pool_options,
            )
        elif value_disagreements:
            from polybot.evaluation.value_disagreements import evaluate_value_disagreements

            summary = evaluate_value_disagreements(
                model_a, model_b, training, mcts, args.games, output=args.disagreement_output,
                checkpoints={"soft_z": str(args.model_a), "opponent": str(args.model_b)},
                target=args.branch_positions, samples_per_game=args.positions_per_game,
                repeats=4 if args.branch_rollouts is None else args.branch_rollouts,
                temperature=0.5 if args.branch_rollout_temperature is None else args.branch_rollout_temperature,
                num_envs=args.num_envs, num_threads=args.mcts_threads, max_pending_leaves=args.max_pending_leaves,
                history=args.visible_action_history, belief_retries=args.belief_retries,
            )
        elif value_regression:
            from polybot.evaluation.value_regression import evaluate_mcts_value_regression

            old_model, _ = load_model(args.old_value_model, device)
            summary = evaluate_mcts_value_regression(
                model_a, old_model, model_b, training, mcts, args.games,
                positions_per_game=args.positions_per_game, divergence_games=args.branch_positions,
                branch_rollouts=3 if args.branch_rollouts is None else args.branch_rollouts,
                rollout_temperature=0.5 if args.branch_rollout_temperature is None else args.branch_rollout_temperature,
                num_threads=args.mcts_threads, max_envs=args.num_envs,
                visible_action_history=args.visible_action_history, max_pending_leaves=args.max_pending_leaves,
                belief_retries=args.belief_retries,
            )
        elif args.mode == "mcts-branch-agreement":
            from polybot.evaluation.mcts_diagnostics import evaluate_saved_branch_agreement

            summary = evaluate_saved_branch_agreement(
                model_a, model_b, training, mcts, args.branch_pairs,
                max_positions=args.branch_positions, max_envs=args.num_envs,
                num_threads=args.mcts_threads, max_pending_leaves=args.max_pending_leaves,
                visible_action_history=args.visible_action_history, belief_retries=args.belief_retries,
                branch_rollouts=args.branch_rollouts,
                rollout_temperature=0.5 if args.branch_rollout_temperature is None else args.branch_rollout_temperature,
            )
        elif args.mode == "mcts-value-ablation":
            seeds = [training.seed + index // 2 for index in range(args.games)]
            pool_options.update(
                model_b_uses_mcts=False,
                map_seeds=seeds,
                replace_failed_pairs=False,
                belief_action_mode="root_shield",
            )
            summary = {}
            for name, scale in (
                ("learned_value", 1.0),
                ("quarter_leaf_value", 0.25),
                ("zero_leaf_value", 0.0),
            ):
                result = evaluate_matches_pool(
                    model_a, model_b, training, mcts, args.games,
                    leaf_value_scale=scale,
                    **{**pool_options, "model_a_label": f"{args.model_a.stem} (leaf value x{scale})"},
                )
                summary[name] = {**result, "leaf_value_scale": scale}

            baseline = summary["learned_value"]
            for variant, metric in (
                ("quarter_leaf_value", "score_gain_quarter_value"),
                ("zero_leaf_value", "score_gain_zero_value"),
            ):
                result = summary[variant]
                valid = (
                    baseline["valid"] and result["valid"]
                    and baseline.get("evaluated_map_seeds") == result.get("evaluated_map_seeds") == seeds
                )
                summary[metric] = (
                    result["model_a_score"] - baseline["model_a_score"] if valid else None
                )
        elif paired_search_mode:
            from polybot.evaluation.mcts_benchmark import evaluate_mcts_search_gain

            seeds = args.map_seeds or tuple(range(training.seed, training.seed + args.games // 2))
            pool_options["prior_scale"] = 1.0
            pool_options["belief_action_mode"] = args.belief_action_mode or "strict"
            if mcts_budget_mode:
                from polybot.evaluation.mcts_benchmark import evaluate_mcts_budget

                evaluate = evaluate_mcts_budget
            elif turn_plan is not None:
                from polybot.evaluation.mcts_benchmark import evaluate_turn_plan_benchmark, evaluate_turn_plan_diagnostics

                evaluate = evaluate_turn_plan_diagnostics if turn_plan_diagnostic_mode else evaluate_turn_plan_benchmark
                pool_options["turn_plan"] = turn_plan
                if turn_plan_diagnostics is not None:
                    pool_options["diagnostics"] = turn_plan_diagnostics
            elif turn_reply is None:
                evaluate = evaluate_mcts_search_gain
            else:
                from polybot.evaluation.mcts_benchmark import evaluate_mcts_turn_reply

                evaluate = evaluate_mcts_turn_reply
                pool_options["turn_reply"] = turn_reply
                pool_options["include_raw"] = args.turn_reply_include_raw
                pool_options["turn_reply_value_scale"] = (
                    1.0 if args.turn_reply_value_scale is None else args.turn_reply_value_scale
                )
            summary = evaluate(
                model_a, model_b, training, mcts, seeds,
                leaf_value_scale=args.leaf_value_scale,
                opponent_leaf_value_scale=args.opponent_leaf_value_scale,
                belief_recovery_cycles=args.belief_recovery_cycles,
                **pool_options,
            )
            summary["configuration"] = {
                **summary.get("configuration", {}),
                "belief_particle_temperature": mcts.belief_particle_temperature,
                "candidate_leaf_value_scale": args.leaf_value_scale,
                "opponent_leaf_value_scale": args.opponent_leaf_value_scale,
                "belief_action_mode": pool_options["belief_action_mode"],
                "max_moves": training.max_moves,
                "map_type": training.map_type,
                "map_size": training.map_size,
                "player_tribes": list(training.player_tribes),
            }
            if not mcts_budget_mode:
                summary["configuration"].update(simulations=mcts.simulations, particles=mcts.particles)
            if turn_reply is not None:
                summary["configuration"]["turn_reply"] = asdict(turn_reply)
                summary["configuration"]["turn_reply_value_scale"] = pool_options["turn_reply_value_scale"]
            if turn_plan is not None:
                summary["configuration"]["turn_plan"] = asdict(turn_plan)
                summary["configuration"]["turn_plan_belief_action_mode"] = "strict"
        else:
            summary = evaluate_matches_pool(
                model_a, model_b, training, mcts, args.games, prior_scale=1.0,
                belief_recovery_cycles=args.belief_recovery_cycles, **pool_options,
            )
    _report(summary, args.json_out)


def _report(summary, path: Path | None) -> None:
    summary = _jsonable(summary)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    diagnostics = summary.get("turn_plan_diagnostics")
    if diagnostics is not None:
        selected = diagnostics["selected_by_kind"]
        print(
            f"turn plan diagnostics | status={diagnostics['status']} | vetoes={selected.get('third_turn_veto', 0)} | "
            f"near_threshold={selected.get('below_threshold', 0)} | paired_repeats="
            f"{diagnostics['completed_paired_repeats']}/{diagnostics['planned_paired_repeats']}",
            file=sys.stderr,
        )
    print_summary(summary)


if __name__ == "__main__":
    main()
