"""Compare playing policies on the same board seeds and player seats."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import replace
from math import sqrt
from time import perf_counter

from ..training.routed_self_play_pool import evaluate_matches_pool


def _map_schedule(map_seeds: Sequence[int]) -> tuple[int, ...]:
    schedule = tuple(int(seed) for seed in map_seeds)
    if not schedule or len(set(schedule)) != len(schedule):
        raise ValueError("the benchmark requires distinct map seeds")
    return schedule


def paired_search_gain(
    map_seeds: Sequence[int],
    raw: Mapping,
    search: Mapping,
    raw_games: Sequence[Mapping],
    search_games: Sequence[Mapping],
    *,
    baseline_name: str = "raw",
    candidate_name: str = "mcts",
    required_arms: Sequence[tuple[Mapping, Sequence[Mapping]]] = (),
) -> dict:
    schedule = _map_schedule(map_seeds)
    expected = {(seed, seat) for seed in schedule for seat in (0, 1)}

    def by_seat(rows):
        return {(int(row["map_seed"]), int(row["model_a_player"])): row for row in rows}

    arms = ((raw, raw_games), (search, search_games), *required_arms)
    arm_rows = [by_seat(games) for _, games in arms]
    raw_rows, search_rows = arm_rows[:2]
    valid = all(
        result["valid"] and len(games) == len(expected) and rows.keys() == expected
        for (result, games), rows in zip(arms, arm_rows, strict=True)
    )
    report = {
        "valid": valid,
        "map_seeds": list(schedule),
        "planned_games_per_arm": len(expected),
        "score_gain": None,
        "score_gain_lower_95": None,
        "score_gain_upper_95": None,
        "terminal_score_gain": None,
        "terminal_paired_maps": 0,
        "paired_maps": [],
    }
    if required_arms:
        report["terminal_map_seeds"] = []
    if not valid:
        compared_names = "benchmark arms" if required_arms else f"{baseline_name} and {candidate_name}"
        report["invalid_reason"] = next(
            (
                result["invalid_reason"]
                for result, _ in arms
                if not result["valid"] and result.get("invalid_reason")
            ),
            f"{compared_names} did not complete the same map and seat schedule",
        )
        return report

    pairs = []
    for seed in schedule:
        raw_pair = [raw_rows[seed, seat] for seat in (0, 1)]
        search_pair = [search_rows[seed, seat] for seat in (0, 1)]
        raw_score = sum(float(game["score_a"]) for game in raw_pair) / 2
        search_score = sum(float(game["score_a"]) for game in search_pair) / 2
        pairs.append({
            "map_seed": seed,
            f"{baseline_name}_score": raw_score,
            f"{candidate_name}_score": search_score,
            "gain": search_score - raw_score,
            "truncated_games": sum(int(game["truncated"]) for game in raw_pair + search_pair),
        })
    gains = [pair["gain"] for pair in pairs]
    mean = sum(gains) / len(gains)
    report.update(score_gain=mean, paired_maps=pairs)
    truncated_seeds = {
        int(game["map_seed"]) for _, games in arms for game in games if game["truncated"]
    }
    terminal_pairs = [pair for pair in pairs if pair["map_seed"] not in truncated_seeds]
    report["terminal_paired_maps"] = len(terminal_pairs)
    if required_arms:
        report["terminal_map_seeds"] = [pair["map_seed"] for pair in terminal_pairs]
    if terminal_pairs:
        report["terminal_score_gain"] = sum(pair["gain"] for pair in terminal_pairs) / len(terminal_pairs)
    # Treat a map, including both seats, as one observation. The normal
    # interval is descriptive, particularly with a small number of maps.
    squared_deviation = sum((gain - mean) ** 2 for gain in gains)
    if len(gains) > 1 and terminal_pairs and squared_deviation > 0.0:
        standard_error = sqrt(squared_deviation / (len(gains) * (len(gains) - 1)))
        report["score_gain_lower_95"] = max(-1.0, mean - 1.96 * standard_error)
        report["score_gain_upper_95"] = min(1.0, mean + 1.96 * standard_error)
    return report


def evaluate_mcts_search_gain(model_a, model_b, training, mcts, map_seeds, **pool_options):
    schedule = _map_schedule(map_seeds)
    paired_seeds = tuple(seed for seed in schedule for _ in range(2))
    options = dict(
        pool_options,
        model_b_uses_mcts=False,
        map_seeds=paired_seeds,
        replace_failed_pairs=False,
    )
    raw_games, search_games = [], []
    args = (model_a, model_b, training, mcts, len(paired_seeds))
    raw = evaluate_matches_pool(*args, model_a_uses_mcts=False, game_callback=raw_games.append, **options)
    search = evaluate_matches_pool(*args, game_callback=search_games.append, **options)
    return {
        "raw": raw,
        "mcts": search,
        **paired_search_gain(schedule, raw, search, raw_games, search_games),
    }


def run_paired_pool_arm(model_a, model_b, training, mcts, map_seeds, **pool_options):
    """Run one frozen arena arm and retain its paired, game-level outcomes."""
    schedule = _map_schedule(map_seeds)
    paired_seeds = tuple(seed for seed in schedule for _ in range(2))
    rows = []
    started = perf_counter()
    result = evaluate_matches_pool(
        model_a, model_b, training, mcts, len(paired_seeds), **{
            **pool_options,
            "model_b_uses_mcts": False,
            "map_seeds": paired_seeds,
            "replace_failed_pairs": False,
            "game_callback": rows.append,
        },
    )
    report = {**result, "elapsed_seconds": perf_counter() - started}
    if result["valid"] or result.get("partial_evaluation"):
        terminal_scores = [game["score_a"] for game in rows if not game["truncated"]]
        report.update(
            terminal_games=len(terminal_scores),
            terminal_wins=terminal_scores.count(1.0),
            terminal_draws=terminal_scores.count(0.5),
            terminal_losses=terminal_scores.count(0.0),
            truncated_games=len(rows) - len(terminal_scores),
        )
    return report, rows


def _terminal_map_scores(result, games):
    """Keep only maps with one terminal result from each seat."""
    if not (result["valid"] or result.get("partial_evaluation")):
        return {}
    by_seed = defaultdict(list)
    for row in games:
        by_seed[int(row["map_seed"])].append(row)
    return {
        seed: sum(float(row["score_a"]) for row in rows) / 2
        for seed, rows in by_seed.items()
        if len(rows) == 2 and {int(row["model_a_player"]) for row in rows} == {0, 1}
        and not any(row["truncated"] for row in rows)
    }


def evaluate_mcts_budget(
    model_a, model_b, training, mcts, map_seeds, *,
    leaf_value_scale=1.0,
    opponent_leaf_value_scale=None,
    budgets=((32, 4), (32, 2), (64, 4)),
    **pool_options,
):
    """Measure native MCTS budgets on identical boards against a frozen raw opponent.

    The budget is the total simulations split across particles. A terminal
    pair counts only if both policies finish both seats on that map. The
    common terminal results additionally require every tested budget to finish
    both seats, so their gains are comparable on the same board subset even
    after the full schedule becomes invalid due to exhausted belief recovery.
    """
    schedule = _map_schedule(map_seeds)
    if not 0 <= leaf_value_scale <= 1:
        raise ValueError("the leaf value scale must be in [0, 1]")
    if opponent_leaf_value_scale is not None and opponent_leaf_value_scale != leaf_value_scale:
        raise ValueError("the budget benchmark requires the same leaf value scale for both players")
    budgets = tuple(dict.fromkeys(budgets))
    if not budgets or any(not 1 <= particles <= simulations for simulations, particles in budgets):
        raise ValueError("each budget requires positive simulations and at most one particle per simulation")

    label = pool_options.pop("model_a_label", "model A")
    options = dict(
        pool_options,
        leaf_value_scale=leaf_value_scale,
        opponent_leaf_value_scale=leaf_value_scale,
    )
    raw, raw_games = run_paired_pool_arm(
        model_a, model_b, training, mcts, schedule,
        **{**options, "model_a_label": f"{label} raw control", "model_a_uses_mcts": False},
    )
    arms, comparisons, budget_settings = {}, {}, {}
    terminal_scores = {"raw": _terminal_map_scores(raw, raw_games)}
    for simulations, particles in budgets:
        name = f"mcts_{simulations}_{particles}"
        budget = replace(mcts, simulations=simulations, particles=particles)
        arm, games = run_paired_pool_arm(
            model_a, model_b, training, budget, schedule,
            **{
                **options, "model_a_label": f"{label} {simulations}/{particles}",
                "model_a_uses_mcts": True, "skip_failed_fixed_pairs": True,
            },
        )
        arms[name] = arm
        terminal_scores[name] = _terminal_map_scores(arm, games)
        budget_settings[name] = {"total_simulations": simulations, "particles": particles}
        comparison = paired_search_gain(
            schedule, raw, arm, raw_games, games, candidate_name=name,
        )
        comparison["elapsed_seconds_over_raw"] = (
            arm["elapsed_seconds"] - raw["elapsed_seconds"] if comparison["valid"] else None
        )
        comparison["elapsed_ratio_vs_raw"] = (
            arm["elapsed_seconds"] / raw["elapsed_seconds"]
            if comparison["valid"] and raw["elapsed_seconds"] > 0 else None
        )
        comparisons[name] = comparison

    valid = all(comparison["valid"] for comparison in comparisons.values())
    common_terminal_seeds = [seed for seed in schedule if all(seed in scores for scores in terminal_scores.values())]
    for name, comparison in comparisons.items():
        gains = [terminal_scores[name][seed] - terminal_scores["raw"][seed] for seed in common_terminal_seeds]
        comparison["common_terminal_score_gain"] = sum(gains) / len(gains) if gains else None

    return {
        "valid": valid,
        "map_seeds": list(schedule),
        "raw": raw,
        "arms": arms,
        "comparisons_vs_raw": comparisons,
        "common_terminal_map_seeds": common_terminal_seeds,
        "common_terminal_games_per_arm": 2 * len(common_terminal_seeds),
        "configuration": {"budgets": budget_settings, "leaf_value_scale": leaf_value_scale},
    }


def _turn_plan_diagnostic_capture(turn_plan, diagnostics, pool_options):
    from .turn_plan_diagnostics import TurnPlanDiagnosticCollector

    if not turn_plan.third_turn_max_actions:
        raise ValueError("turn-plan diagnostics require a positive third-turn budget")
    settings = dict(diagnostics)
    margin = settings.pop("margin")
    collector = TurnPlanDiagnosticCollector(batch_size=pool_options.get("max_envs", 4), **settings)
    return collector, {
        "plan_diagnostic_callback": collector.capture,
        "plan_diagnostic_margin": margin,
        "plan_diagnostic_third_turn_max_actions": turn_plan.third_turn_max_actions,
    }


def _turn_plan_diagnostic_report(collector, model_a, model_b, training, diagnostics, pool_options):
    result = collector.report(
        model_a, model_b, training, visible_action_history=pool_options.get("visible_action_history", 0),
    )
    result["margin_below_threshold"] = diagnostics["margin"]
    return result


def evaluate_turn_plan_diagnostics(model_a, model_b, training, mcts, map_seeds, *, turn_plan, diagnostics, **pool_options):
    """Play the follow-up planner and audit its rejects without running the other arms."""
    collector, capture = _turn_plan_diagnostic_capture(turn_plan, diagnostics, pool_options)
    label = pool_options.get("model_a_label", "model A")
    arm, _ = run_paired_pool_arm(model_a, model_b, training, mcts, map_seeds, **{
        **pool_options, **capture, "turn_plan": turn_plan, "model_a_uses_mcts": False,
        "model_a_label": f"{label} (turn-plan diagnostics)",
    })
    return {
        "turn_plan_third_turn": arm,
        "turn_plan_diagnostics": _turn_plan_diagnostic_report(
            collector, model_a, model_b, training, diagnostics, pool_options,
        ),
    }


def evaluate_turn_plan_benchmark(model_a, model_b, training, mcts, map_seeds, *, turn_plan, diagnostics=None, **pool_options):
    """Compare raw, native MCTS and each full-turn planner on the same pair schedule."""
    schedule = _map_schedule(map_seeds)
    args = (model_a, model_b, training, mcts, schedule)
    use_third_turn = turn_plan.third_turn_max_actions > 0
    two_turn_plan = replace(turn_plan, third_turn_max_actions=0) if use_third_turn else turn_plan
    variants = [
        ("raw", "raw", None),
        ("mcts", "native MCTS", None),
        ("turn_plan", "turn plan", two_turn_plan),
    ]
    if use_third_turn:
        variants.append(("turn_plan_third_turn", "turn plan with follow-up", turn_plan))
    collector, capture = (None, {}) if diagnostics is None else _turn_plan_diagnostic_capture(
        turn_plan, diagnostics, pool_options,
    )

    arms = {}
    label = pool_options.get("model_a_label", "model A")
    for name, mode, configuration in variants:
        options = {
            **pool_options,
            "model_a_uses_mcts": name == "mcts",
            "model_a_label": f"{label} ({mode})",
        }
        if configuration is not None:
            options["turn_plan"] = configuration
        if name == "turn_plan_third_turn":
            options.update(capture)
        arms[name] = run_paired_pool_arm(*args, **options)

    report = {name: result for name, (result, _) in arms.items()}
    comparisons = [("raw", "mcts"), ("raw", "turn_plan"), ("mcts", "turn_plan")]
    if use_third_turn:
        comparisons.extend((("raw", "turn_plan_third_turn"), ("turn_plan", "turn_plan_third_turn")))
    for baseline_name, candidate_name in comparisons:
        baseline, baseline_games = arms[baseline_name]
        candidate, candidate_games = arms[candidate_name]
        baseline_seconds = baseline["elapsed_seconds"]
        report[f"{candidate_name}_vs_{baseline_name}"] = {
            **paired_search_gain(
                schedule, baseline, candidate, baseline_games, candidate_games,
                baseline_name=baseline_name, candidate_name=candidate_name,
            ),
            "overhead_seconds": candidate["elapsed_seconds"] - baseline_seconds,
            "elapsed_ratio": candidate["elapsed_seconds"] / baseline_seconds if baseline_seconds else None,
        }
    if collector is not None:
        report["turn_plan_diagnostics"] = _turn_plan_diagnostic_report(
            collector, model_a, model_b, training, diagnostics, pool_options,
        )
    return report


def evaluate_mcts_turn_reply(model_a, model_b, training, mcts, map_seeds, *, turn_reply, include_raw=False, **pool_options):
    """Compare native MCTS and turn-reply variants against a fixed raw opponent.

    Terminal gains use the maps where all requested arms finish both seats.
    Scheduled-horizon gains treat a move cap as a draw. If the full benchmark
    is invalid, raw-control comparisons can still report complete pairs of arms.
    """
    if turn_reply is None:
        raise ValueError("the benchmark requires a turn-reply configuration")
    schedule = _map_schedule(map_seeds)
    args = (model_a, model_b, training, mcts, schedule)
    options = {**pool_options, "model_a_uses_mcts": True}

    def run_arm(label, **arm_options):
        return run_paired_pool_arm(*args, **{**options, "model_a_label": label, **arm_options})

    use_followup = turn_reply.third_turn_max_actions > 0
    reply_config = replace(turn_reply, third_turn_max_actions=0) if use_followup else turn_reply
    arms = {}
    if include_raw:
        arms["raw"] = run_arm("raw baseline", model_a_uses_mcts=False)
    arms["baseline"] = run_arm("baseline MCTS")
    arms["turn_reply"] = run_arm("MCTS with turn reply", turn_reply=reply_config)
    if use_followup:
        arms["turn_followup"] = run_arm("MCTS with turn reply and follow-up", turn_reply=turn_reply)

    def compare(baseline_name, candidate_name, *, require_all_arms=True):
        baseline, baseline_games = arms[baseline_name]
        candidate, candidate_games = arms[candidate_name]
        baseline_seconds = baseline["elapsed_seconds"]
        candidate_seconds = candidate["elapsed_seconds"]
        common_arms = tuple(
            arm for name, arm in arms.items()
            if require_all_arms and name not in (baseline_name, candidate_name)
        )
        return {
            "overhead_seconds": candidate_seconds - baseline_seconds,
            "elapsed_ratio": candidate_seconds / baseline_seconds if baseline_seconds > 0 else None,
            **paired_search_gain(
                schedule, baseline, candidate, baseline_games, candidate_games,
                baseline_name=baseline_name, candidate_name=candidate_name,
                required_arms=common_arms,
            ),
        }

    report = {name: result for name, (result, _) in arms.items()}
    report.update(compare("baseline", "turn_reply"))
    if use_followup:
        report["turn_followup_vs_baseline"] = compare("baseline", "turn_followup")
        report["turn_followup_vs_turn_reply"] = compare("turn_reply", "turn_followup")
    if include_raw:
        for name in arms:
            if name != "raw":
                report[f"{name}_vs_raw"] = compare("raw", name, require_all_arms=report["valid"])
    return report
