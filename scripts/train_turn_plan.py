"""Fit and evaluate incremental improvements to selective full-turn planning."""

from __future__ import annotations

import argparse
from dataclasses import replace
from math import isfinite
from pathlib import Path

from _bootstrap import add_local_source_root

add_local_source_root()

import torch

from polybot.config import MCTSConfig
from polybot.evaluation.mcts_benchmark import evaluate_turn_plan_diagnostics
from polybot.infrastructure.device import select_device
from polybot.infrastructure.model_io import load_model
from polybot.training.cli import (
    add_environment_options,
    add_run_options,
    add_turn_plan_diagnostic_options,
    add_turn_plan_options,
    print_summary,
    training_config_from_args,
    training_run_from_args,
    turn_plan_config_from_args,
    turn_plan_diagnostic_options_from_args,
)
from polybot.training.flat_experiments import FlatImprovements, isolated_rng
from polybot.training.turn_plan_curriculum import TurnPlanCurriculum, run_turn_plan_round


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_environment_options(parser)
    add_run_options(parser)
    add_turn_plan_options(parser, third_turn=True)
    add_turn_plan_diagnostic_options(parser)
    parser.add_argument("--model-in", type=Path, required=True)
    parser.add_argument("--opponent", type=Path, required=True, help="Frozen raw opponent for the paired arenas")
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-prefix", default="turn-plan")
    parser.add_argument("--replay-dir", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--evaluation-seed", type=int, required=True)
    parser.add_argument("--collection-maps", type=int, default=12)
    parser.add_argument("--selection-maps", type=int, default=6)
    parser.add_argument("--arena-maps", type=int, default=12)
    parser.add_argument("--minimum-arena-maps", type=int, default=8)
    parser.add_argument("--turn-plan-diagnostic-maps", type=int, default=4,
                        help="Number of additional paired maps for the enabled post-round diagnostic")
    parser.add_argument("--native-mcts-transfer-maps", type=int, default=0,
                        help="Fresh paired maps for an MCTS@32 test of an admitted value head (0 disables)")
    parser.add_argument("--minimum-gain", type=float, default=0.02)
    parser.add_argument("--pairs-per-game", type=int, default=3)
    parser.add_argument("--rollout-repeats", type=int, default=3)
    parser.add_argument("--rollout-max-actions", type=int, default=640)
    parser.add_argument("--rollout-temperature", type=float, default=0.5)
    parser.add_argument("--minimum-informative-pairs", type=int, default=6)
    parser.add_argument("--value-updates", type=int, default=96)
    parser.add_argument("--value-batch-size", type=int, default=64)
    parser.add_argument("--value-learning-rate", type=float, default=0.00005)
    parser.add_argument("--policy-updates", type=int, default=0,
                        help="Opt-in distillation steps, after a teacher passes the paired arena")
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--visible-action-history", type=int, default=32)
    parser.add_argument("--belief-retries", type=int, default=4)
    parser.add_argument("--belief-particle-temperature", type=float, default=0.15)
    parser.add_argument("--mcts-max-actions", type=int, default=1024, help="Native public packet allocation size")
    args = parser.parse_args()
    if (args.rounds < 1 or args.num_envs < 2 or args.num_threads < 1 or args.max_moves < 1
            or args.value_updates < 1 or args.value_batch_size < 2
            or not isfinite(args.value_learning_rate) or args.value_learning_rate <= 0
            or args.belief_retries < 0 or not 0 <= args.visible_action_history <= 1024
            or not 0 < args.evaluation_seed < 2**31):
        parser.error("require positive training budgets, a valid history and seed, and at least two environments")
    if Path(args.checkpoint_prefix).name != args.checkpoint_prefix or not args.checkpoint_prefix:
        parser.error("--checkpoint-prefix must be a nonempty filename prefix")
    try:
        training = training_config_from_args(args)
        plan = turn_plan_config_from_args(args)
        diagnostics = turn_plan_diagnostic_options_from_args(args)
        if diagnostics is not None and args.turn_plan_diagnostic_maps < 1:
            parser.error("enabled turn plan diagnostics require at least one diagnostic map")
        if not plan.value_scale:
            parser.error("turn plan value fitting requires a positive --turn-plan-value-scale")
        settings = TurnPlanCurriculum(
            collection_maps=args.collection_maps, selection_maps=args.selection_maps,
            arena_maps=args.arena_maps, minimum_arena_maps=args.minimum_arena_maps,
            minimum_gain=args.minimum_gain, pairs_per_game=args.pairs_per_game,
            rollout_repeats=args.rollout_repeats, rollout_max_actions=args.rollout_max_actions,
            rollout_temperature=args.rollout_temperature, minimum_informative_pairs=args.minimum_informative_pairs,
            policy_updates=args.policy_updates,
            diagnostic_maps=args.turn_plan_diagnostic_maps if diagnostics is not None else 0,
            native_transfer_maps=args.native_mcts_transfer_maps,
        )
        value_settings = FlatImprovements(
            value_updates=args.value_updates, value_batch_size=args.value_batch_size,
            value_learning_rate=args.value_learning_rate, value_capacity=args.replay_capacity,
        )
        mcts = MCTSConfig(simulations=1, particles=1, native_max_actions=args.mcts_max_actions,
                          belief_particle_temperature=args.belief_particle_temperature)
    except ValueError as error:
        parser.error(str(error))

    from PolyEnv import SelfPlayPool

    if not hasattr(SelfPlayPool, "step_public_into_checked"):
        parser.error("install the current PolyEnv with public checked stepping")
    torch.set_num_threads(args.num_threads)
    device = select_device(args.device)
    model, _ = load_model(args.model_in, device)
    opponent, _ = load_model(args.opponent, device)
    pool_options = {
        "max_envs": args.num_envs, "num_threads": args.num_threads,
        "visible_action_history": args.visible_action_history, "belief_retries": args.belief_retries,
        "model_b_label": args.opponent.stem,
    }
    run = training_run_from_args(args, "turn_plan")
    rounds = []
    checkpoint = args.model_in
    for index in range(1, args.rounds + 1):
        child = run.child(f"round_{index:03d}")
        round_seed = (training.seed - 1 + (index - 1) * 10_000_019) % (2**31 - 1) + 1
        round_training = replace(training, seed=round_seed)
        report = run_turn_plan_round(
            model, opponent, round_training,
            mcts, plan, settings, value_settings, evaluation_seed=args.evaluation_seed + (index - 1) * 20_000_033,
            replay_directory=args.replay_dir, checkpoint_dir=args.checkpoint_dir,
            checkpoint_prefix=args.checkpoint_prefix, pool_options=pool_options, run=child,
        )
        checkpoint = report["policy_checkpoint"] or report["value_checkpoint"] or checkpoint
        fit = report["value_fit"]
        summary = {
            "round": index, "replay_pairs": report["replay_pairs"],
            "value_fit_reason": fit.get("reason"), "value_accepted": report["value_accepted"],
            "policy_accepted": report["policy_accepted"], "incumbent": str(checkpoint),
            "summary": str(child.directory / "summary.json"),
        }
        if plan.third_turn_max_actions:
            summary.update(followup_replay_pairs=report["followup_replay_pairs"],
                           followup_selection_pairs=report["followup_selection_pairs"],
                           followup_train_informative_pairs=fit["train_informative_pairs"],
                           followup_selection_informative_pairs=fit["selection_informative_pairs"])
        if "native_value_transfer" in report:
            transfer = report["native_value_transfer"]
            summary["native_value_transfer"] = {key: transfer[key] for key in ("accepted", "reason")}
        if diagnostics is not None:
            maps = report["maps"]["diagnostics"]
            try:
                with isolated_rng():
                    audit = evaluate_turn_plan_diagnostics(
                        model, opponent, replace(round_training, seed=maps[0]), mcts, maps,
                        turn_plan=plan if plan.third_turn_max_actions else replace(plan, third_turn_max_actions=16),
                        diagnostics=diagnostics, **pool_options,
                    )
            except (RuntimeError, ValueError) as error:
                report["turn_plan_diagnostics"] = {
                    "status": "audit_failed", "selected_positions": 0, "completed_paired_repeats": 0,
                    "positions": [], "error": f"{type(error).__name__}: {error}",
                }
            else:
                report.update(audit)
            diagnostic = report["turn_plan_diagnostics"]
            summary["diagnostic"] = {
                name: diagnostic[name] for name in ("status", "selected_positions", "completed_paired_repeats")
            }
            if diagnostic.get("error"):
                summary["diagnostic"]["error"] = diagnostic["error"]
            child.event("turn_plan_diagnostics", **summary["diagnostic"])
            print(f"turn plan diagnostics | status={diagnostic['status']} | positions={diagnostic['selected_positions']} | "
                  f"completed_paired_repeats={diagnostic['completed_paired_repeats']}", flush=True)
        child.finish(report, plots=False)
        rounds.append(summary)
        run.event("turn_plan_round", **summary)
        followups = ""
        if plan.third_turn_max_actions:
            followups = (f" | followup_pairs={report['followup_replay_pairs']} | "
                         f"followup_informative={fit['train_informative_pairs']}/{fit['selection_informative_pairs']}")
        print(f"turn plan round {index}/{args.rounds} | pairs={report['replay_pairs']}{followups} | "
              f"value_accepted={int(report['value_accepted'])} | policy_accepted={int(report['policy_accepted'])}", flush=True)
    result = {"rounds": rounds, "incumbent": str(checkpoint), "run_dir": str(run.directory)}
    run.finish(result, plots=False)
    print_summary(result)


if __name__ == "__main__":
    main()
