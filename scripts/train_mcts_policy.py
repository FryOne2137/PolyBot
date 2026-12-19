"""Distil a native MCTS decision only after paired terminal continuations verify it."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from math import isfinite
from pathlib import Path
from uuid import uuid4

from _bootstrap import add_local_source_root

add_local_source_root()

import torch

from polybot.config import MCTSConfig
from polybot.infrastructure.device import select_device
from polybot.infrastructure.model_io import load_model
from polybot.training.cli import (
    add_environment_options,
    add_run_options,
    print_summary,
    training_config_from_args,
    training_run_from_args,
)
from polybot.training.flat_experiments import model_fingerprint
from polybot.training.mcts_policy_curriculum import MCTSPolicyCurriculum, run_mcts_policy_round
from polybot.training.mcts_value_replay import value_replay_identity


def _arguments(argv: list[str] | None) -> tuple[argparse.ArgumentParser, argparse.Namespace]:
    defaults = MCTSPolicyCurriculum()
    parser = argparse.ArgumentParser(description=__doc__)
    add_environment_options(parser)
    add_run_options(parser)
    parser.set_defaults(max_moves=1600)
    parser.add_argument("--model-in", type=Path, required=True, help="Current incumbent model checkpoint")
    parser.add_argument("--opponent", type=Path, required=True, help="Frozen raw opponent checkpoint")
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-prefix", default="mcts-policy")
    parser.add_argument("--replay-dir", type=Path, required=True, help="Keep this directory when resuming an incumbent")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--evaluation-seed", type=int, required=True)
    parser.add_argument("--replay-only", action="store_true", help="Fit from saved replay without collecting new games")
    parser.add_argument("--proposal-in", type=Path, help="Run the held-out arena for a saved proposal without fitting it")
    parser.add_argument("--screen-only", action="store_true", help="Select and save a proposal after candidate screening")
    parser.add_argument(
        "--arena-on-positive-screen", action="store_true",
        help="Run the arena on fresh maps only if the confirmation-screen winner scores above the incumbent",
    )
    parser.add_argument("--collection-maps", type=int, default=defaults.collection_maps)
    parser.add_argument("--arena-maps", type=int, default=defaults.arena_maps)
    parser.add_argument("--minimum-arena-maps", type=int, default=defaults.minimum_arena_maps)
    parser.add_argument("--arena-max-moves", type=int, help="Override the move limit for held-out games only")
    parser.add_argument("--positions-per-game", type=int, default=defaults.positions_per_game)
    parser.add_argument("--hypotheses", type=int, default=defaults.hypotheses, help="Belief worlds per verified decision")
    parser.add_argument("--rollout-repeats", type=int, default=defaults.rollout_repeats)
    parser.add_argument("--rollout-max-repeats", type=int, default=defaults.rollout_max_repeats,
                        help="With --three-turn, extend selected paired continuations to this repeat cap")
    parser.add_argument("--rollout-tie-extension-fraction", type=float, default=defaults.rollout_tie_extension_fraction,
                        help="Fraction of initially tied pairs eligible for additional paired continuations")
    parser.add_argument("--rollout-temperature", type=float, default=defaults.rollout_temperature)
    parser.add_argument("--rollout-max-actions", type=int, default=defaults.rollout_max_actions)
    parser.add_argument("--rollout-batch-size", type=int, default=defaults.rollout_batch_size,
                        help="Concurrent terminal continuations with refilling; defaults to fixed batches of --num-envs")
    parser.add_argument("--minimum-paired-repeats", type=int, default=defaults.minimum_paired_repeats)
    parser.add_argument("--minimum-positive-positions", type=int, default=defaults.minimum_positive_positions,
                        help="Minimum verified replay examples (either preferred move in three-turn mode)")
    parser.add_argument("--policy-updates", type=int, default=defaults.policy_updates,
                        help="Optimizer updates per fit, or per block with --policy-fit-blocks")
    parser.add_argument(
        "--policy-fit-attempts", type=int,
        help="Fits per round, defaulting to two for three-turn training and one otherwise",
    )
    parser.add_argument(
        "--policy-fit-blocks", type=int, default=defaults.policy_fit_blocks,
        help="Sequential training blocks per three-turn round. Use at least two blocks, or zero to disable",
    )
    parser.add_argument(
        "--candidate-screen-maps", type=int, default=defaults.candidate_screen_maps,
        help="Paired maps for the first candidate screen",
    )
    parser.add_argument(
        "--candidate-screen-finalists", type=int, default=defaults.candidate_screen_finalists,
        help="Number of candidates to advance to a second screen",
    )
    parser.add_argument(
        "--candidate-confirmation-maps", type=int, default=defaults.candidate_confirmation_maps,
        help="Fresh paired maps for the finalists. Zero skips the second screen",
    )
    parser.add_argument("--policy-learning-rate", type=float, default=defaults.policy_learning_rate,
                        help="Learning rate for the heads being fitted")
    parser.add_argument("--policy-anchor-weight", type=float, default=defaults.policy_anchor_weight)
    parser.add_argument("--minimum-gain", type=float, default=defaults.minimum_gain)
    parser.add_argument("--simulations", type=int, help="Native simulations per decision (32 by default, 64 with --three-turn)")
    parser.add_argument("--particles", type=int, help="Belief particles (4 by default, 2 with --three-turn)")
    parser.add_argument("--search-top-actions", type=int, default=0)
    parser.add_argument("--value-scale", type=float, default=0.25, help="Same neural leaf scale for both players")
    parser.add_argument("--belief-particle-temperature", type=float, default=0.15)
    parser.add_argument("--belief-action-mode", choices=("strict", "root_shield"), default="root_shield")
    parser.add_argument("--belief-retries", type=int, default=4)
    parser.add_argument("--belief-recovery-cycles", type=int, default=2)
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--max-pending-leaves", type=int, default=4)
    parser.add_argument("--visible-action-history", type=int, default=32)
    parser.add_argument("--mcts-max-actions", type=int, default=1024)
    three_turn = parser.add_argument_group("Three-turn policy teacher")
    three_turn.add_argument(
        "--three-turn", action="store_true",
        help="Compare complete turn rollouts and train policy, value and belief jointly",
    )
    three_turn.add_argument(
        "--three-turn-reply-max-actions", type=int, default=64,
        help="Per-branch action cap through the end of the opponent's turn",
    )
    three_turn.add_argument(
        "--three-turn-next-max-actions", type=int, default=32,
        help="Per-branch action cap for the next own turn. Zero scores after the opponent's reply",
    )
    three_turn.add_argument("--three-turn-min-gain", type=float, default=0.05)
    three_turn.add_argument(
        "--three-turn-require-particle-agreement", action="store_true",
        help="Keep raw when the search challenger loses on either matched belief world",
    )
    three_turn.add_argument(
        "--completed-plan-targets", action="store_true",
        help="Label terminal continuations from completed plans and train paired value at their leaves",
    )
    args = parser.parse_args(argv)
    if not args.three_turn and (args.completed_plan_targets or args.three_turn_require_particle_agreement):
        parser.error("--completed-plan-targets and --three-turn-require-particle-agreement require --three-turn")
    if args.arena_on_positive_screen and (args.screen_only or args.proposal_in is not None):
        parser.error("--arena-on-positive-screen is mutually exclusive with --screen-only and --proposal-in")
    if args.policy_fit_blocks:
        if args.policy_fit_blocks < 2 or not args.three_turn:
            parser.error("--policy-fit-blocks requires --three-turn and at least two blocks")
        if args.policy_fit_attempts is not None or args.proposal_in is not None:
            parser.error("--policy-fit-blocks is mutually exclusive with --policy-fit-attempts and --proposal-in")
        args.policy_fit_attempts = 1
    if args.proposal_in is not None:
        if args.screen_only:
            parser.error("--screen-only and --proposal-in are mutually exclusive")
        args.replay_only = True
        if args.proposal_in.resolve() in (args.model_in.resolve(), args.opponent.resolve()):
            parser.error("--proposal-in must identify a separate checkpoint from --model-in and --opponent")
    if args.policy_fit_attempts is None:
        args.policy_fit_attempts = 2 if args.three_turn and args.proposal_in is None else 1
    if args.arena_max_moves is not None and args.arena_max_moves < 1:
        parser.error("--arena-max-moves must be positive")
    if args.simulations is None:
        args.simulations = 64 if args.three_turn else 32
    if args.particles is None:
        args.particles = 2 if args.three_turn else 4
    if args.three_turn and (args.simulations, args.particles, args.hypotheses) != (64, 2, 2):
        parser.error("--three-turn requires --simulations 64, --particles 2 and --hypotheses 2")
    if args.rollout_max_repeats is not None:
        if args.rollout_max_repeats < args.rollout_repeats:
            parser.error("--rollout-max-repeats must be at least --rollout-repeats")
        if args.rollout_max_repeats > args.rollout_repeats and not args.three_turn:
            parser.error("--rollout-max-repeats above --rollout-repeats requires --three-turn")
    if not isfinite(args.rollout_tie_extension_fraction) or not 0 <= args.rollout_tie_extension_fraction <= 1:
        parser.error("--rollout-tie-extension-fraction must be finite and between zero and one")
    if (args.rounds < 1 or args.num_envs < 2 or args.simulations < 2 or args.belief_retries < 0
            or args.search_top_actions < 0 or not 0 <= args.visible_action_history <= 1024
            or min(args.num_threads, args.max_moves, args.particles, args.max_pending_leaves,
                   args.mcts_max_actions, args.belief_recovery_cycles) < 1):
        parser.error("require valid search budgets, positive rounds and at least two environments")
    if not 0 < args.evaluation_seed < 2**31 or not 0 <= args.value_scale <= 1:
        parser.error("require a positive 31-bit evaluation seed and --value-scale in [0, 1]")
    if not args.checkpoint_prefix or Path(args.checkpoint_prefix).name != args.checkpoint_prefix:
        parser.error("--checkpoint-prefix must be a nonempty filename prefix")
    return parser, args


def _log_arena(arena):
    maps = f"maps={len(arena['terminal_maps'])}/{arena['planned_maps']} | required={arena['minimum_terminal_maps']}"
    if not arena["valid"]:
        print(f"MCTS policy arena | {maps} | invalid | reason={arena['invalid_reason']}", flush=True)
        return
    scores = arena["terminal_scores"]
    scores_text = " | ".join(f"{name}={scores[name]:.4f}" for name in ("old_raw", "old_mcts", "new_raw", "new_mcts"))
    failed = ",".join(arena["failed_comparisons"]) or "none"
    print(f"MCTS policy arena | {maps} | {scores_text} | failed={failed}", flush=True)


def _log_turn_collection(collection, *, third_turn):
    chunks = collection["arena_chunks"]
    attempted = sum(chunk.get("three_turn_attempted_roots", 0) for chunk in chunks)
    scored = sum(chunk.get("three_turn_scored_roots", 0) for chunk in chunks)
    selected = sum(chunk.get("three_turn_changed_moves", 0) for chunk in chunks)
    disagreed = sum(chunk.get("three_turn_particle_disagreement_roots", 0) for chunk in chunks)
    simulated = sum(chunk.get("three_turn_simulated_actions", 0) for chunk in chunks)
    horizon = "three-turn" if third_turn else "turn-reply"
    print(f"MCTS {horizon} | attempted={attempted} | completed={scored} | selected={selected} | "
          f"verified={collection['targets']} | disagreement_vetoes={disagreed} | simulated={simulated}", flush=True)
    if "verified_per_hour" in collection:
        print(f"MCTS preferences | raw={collection['raw_preferred']} | mcts={collection['mcts_preferred']} | "
              f"verified/hour={collection['verified_per_hour']:.1f}", flush=True)
    adaptive = collection.get("adaptive_rollouts", {})
    if adaptive.get("enabled"):
        print(f"MCTS adaptive rollouts | repeats={adaptive['initial_repeats']}->{adaptive['max_repeats']} | "
              f"extended={adaptive['extended_pairs']} | informative={adaptive['informative_pairs_extended']} | "
              f"incomplete={adaptive['incomplete_pairs_extended']} | tied={adaptive['tied_pairs_extended']} | "
              f"verified={adaptive['initial_targets']}->{adaptive['verified_targets']} | "
              f"rescued={adaptive['rescued_targets']} | dropped={adaptive['dropped_targets']} | "
              f"reversed={adaptive['reversed_targets']}", flush=True)
    weights = collection.get("preference_weights") or {}
    if weights.get("mean") is not None:
        print(f"MCTS preference confidence | mean={weights['mean']:.4f} | median={weights['median']:.4f} | "
              f"min={weights['min']:.4f} | max={weights['max']:.4f}", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser, args = _arguments(argv)

    try:
        verified_turn_reply = None
        if args.three_turn:
            from polybot.evaluation.verified_turn_reply import VerifiedTurnReplyConfig

            verified_turn_reply = VerifiedTurnReplyConfig(
                max_reply_actions=args.three_turn_reply_max_actions,
                max_next_turn_actions=args.three_turn_next_max_actions,
                min_gain=args.three_turn_min_gain,
                require_particle_agreement=args.three_turn_require_particle_agreement,
            )
        training = training_config_from_args(args)
        settings = MCTSPolicyCurriculum(
            collection_maps=args.collection_maps, arena_maps=args.arena_maps,
            minimum_arena_maps=args.minimum_arena_maps, positions_per_game=args.positions_per_game,
            hypotheses=args.hypotheses, rollout_repeats=args.rollout_repeats,
            rollout_temperature=args.rollout_temperature, rollout_max_actions=args.rollout_max_actions,
            rollout_batch_size=args.rollout_batch_size,
            rollout_max_repeats=args.rollout_max_repeats,
            rollout_tie_extension_fraction=args.rollout_tie_extension_fraction,
            completed_plan_targets=args.completed_plan_targets,
            minimum_paired_repeats=args.minimum_paired_repeats,
            minimum_positive_positions=args.minimum_positive_positions, policy_updates=args.policy_updates,
            policy_learning_rate=args.policy_learning_rate, policy_anchor_weight=args.policy_anchor_weight,
            minimum_gain=args.minimum_gain,
            replay_only=args.replay_only, arena_max_moves=args.arena_max_moves,
            policy_fit_attempts=args.policy_fit_attempts, policy_fit_blocks=args.policy_fit_blocks,
            candidate_screen_maps=args.candidate_screen_maps,
            screen_only=args.screen_only, candidate_screen_finalists=args.candidate_screen_finalists,
            candidate_confirmation_maps=args.candidate_confirmation_maps,
            arena_on_positive_screen=args.arena_on_positive_screen,
        )
        mcts = MCTSConfig(
            simulations=args.simulations, particles=args.particles, temperature=0.0, root_dirichlet_epsilon=0.0,
            search_top_actions=args.search_top_actions, native_threads=args.num_threads,
            native_max_actions=args.mcts_max_actions, belief_particle_temperature=args.belief_particle_temperature,
        )
    except ValueError as error:
        parser.error(str(error))

    from PolyEnv import SelfPlayPool

    if not all(hasattr(SelfPlayPool, name) for name in (
        "clear_actor_search", "submit_actor_beliefs", "step_public_into_checked",
    )):
        parser.error("install the current PolyEnv actor-only search support")
    torch.set_num_threads(args.num_threads)
    device = select_device(args.device)
    candidate, _ = load_model(args.model_in, device)
    opponent, _ = load_model(args.opponent, device)
    candidate.eval()
    opponent.eval().requires_grad_(False)
    proposal_options = {}
    if args.proposal_in is not None:
        proposal, _ = load_model(args.proposal_in, device)
        proposal_options["proposal"] = proposal.eval().requires_grad_(False)
    pool_options = {
        "max_envs": args.num_envs,
        "num_threads": args.num_threads,
        "max_pending_leaves": args.max_pending_leaves,
        "visible_action_history": args.visible_action_history,
        "belief_retries": args.belief_retries,
        "belief_recovery_cycles": args.belief_recovery_cycles,
        "belief_action_mode": args.belief_action_mode,
        "prior_scale": 0.0,
        "leaf_value_scale": args.value_scale,
        "opponent_leaf_value_scale": args.value_scale,
    }
    replay_pool_options = dict(pool_options)
    if verified_turn_reply is not None:
        pool_options["verified_turn_reply"] = verified_turn_reply
        replay_pool_options["verified_turn_reply"] = verified_turn_reply.replay_options()
    replay_identity = {
        **value_replay_identity(candidate, training, visible_action_history=args.visible_action_history),
        "feature_source": "verified_native_mcts_decision",
        "candidate": model_fingerprint(candidate),
        "opponent": model_fingerprint(opponent),
        "mcts": asdict(mcts),
        "pool": replay_pool_options,
        "hypotheses": settings.hypotheses,
        "rollout_repeats": settings.rollout_repeats,
        "rollout_temperature": settings.rollout_temperature,
        "rollout_max_actions": settings.rollout_max_actions,
        "minimum_paired_repeats": settings.minimum_paired_repeats,
    }
    replay_directory = args.replay_dir.resolve()
    replay_directory.mkdir(parents=True, exist_ok=True)
    seed_ledger = replay_directory / "maps.sqlite"
    run = training_run_from_args(args, "mcts_policy")
    run.write_config(training=training, mcts=mcts, settings=settings, seed_ledger=seed_ledger,
                     replay_identity=replay_identity, resolved_device=str(device))
    results = []
    incumbent = str(args.model_in)
    proposal_checkpoint = None
    for index in range(1, args.rounds + 1):
        child = run.child(f"round_{index:03d}")
        collection_seed = (training.seed - 1 + (index - 1) * 10_000_019) % (2**31 - 1) + 1
        evaluation_seed = (args.evaluation_seed - 1 + (index - 1) * 20_000_033) % (2**31 - 1) + 1
        destination = args.checkpoint_dir / f"{args.checkpoint_prefix}-{index:03d}-{uuid4().hex[:12]}.pt"
        report = run_mcts_policy_round(
            candidate, opponent, replace(training, seed=collection_seed), mcts, settings,
            evaluation_seed=evaluation_seed, seed_ledger=seed_ledger, run_directory=child.directory,
            replay_directory=replay_directory, replay_identity=replay_identity, pool_options=pool_options,
            checkpoint_path=destination, **proposal_options,
        )
        incumbent = report.get("policy_checkpoint") or incumbent
        round_proposal = report.get("proposal_checkpoint") or args.proposal_in
        if round_proposal is not None:
            proposal_checkpoint = str(round_proposal)
            report["proposal_checkpoint"] = proposal_checkpoint
        if settings.replay_only:
            source = "checkpoint" if args.proposal_in is not None else "replay"
            print(f"MCTS proposal | source={source} | replay={report.get('replay_targets', 0)} | "
                  f"checkpoint={round_proposal}", flush=True)
        child.finish(report, plots=False)
        if verified_turn_reply is not None:
            if not settings.replay_only:
                _log_turn_collection(
                    report["collection"], third_turn=verified_turn_reply.max_next_turn_actions > 0,
                )
            fit = report.get("policy_fit", {})
            print(f"MCTS joint fit | policy={fit.get('policy_updates', 0)} | "
                  f"value={fit.get('value_updates', 0)} | belief={fit.get('belief_updates', 0)} | "
                  f"terminal labels={report.get('auxiliary_terminal_value_targets', 0)} | "
                  f"hidden-map labels={report.get('auxiliary_hidden_belief_targets', 0)} | "
                  f"engine labels={report.get('auxiliary_engine_action_constraint_targets', 0)} | "
                  f"engine samples={fit.get('engine_action_constraint_samples', 0)} | "
                  f"paired value samples={fit.get('paired_value_samples', 0)}", flush=True)
        if "policy_arena" in report:
            _log_arena(report["policy_arena"])
        summary = {
            "round": index,
            "policy_accepted": report["policy_accepted"],
            "reason": report["reason"],
            "incumbent": str(incumbent),
            "proposal_checkpoint": str(round_proposal) if round_proposal is not None else None,
            "summary": str(child.directory / "summary.json"),
        }
        selection = report.get("candidate_selection")
        if selection is not None:
            summary["selected_variant"] = selection["selected_variant"]
            summary["selected_gain"] = selection.get("selected_gain")
            summary["candidate_variants"] = len(selection["variants"])
        results.append(summary)
        run.event("mcts_policy_round", **summary)
        print(f"MCTS policy round {index}/{args.rounds} | accepted={int(summary['policy_accepted'])} | "
              f"reason={summary['reason']}", flush=True)
    result = {"rounds": results, "incumbent": str(incumbent), "run_dir": str(run.directory)}
    if proposal_checkpoint is not None:
        result["proposal_checkpoint"] = proposal_checkpoint
    if verified_turn_reply is not None:
        result["verified_turn_reply"] = asdict(verified_turn_reply)
    run.finish(result, plots=False)
    print_summary(result)


if __name__ == "__main__":
    main()
