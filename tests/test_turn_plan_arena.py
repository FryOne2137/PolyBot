from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from polybot.config import TrainingConfig
from polybot.evaluation import mcts_benchmark, turn_plan
from polybot.planning.turn_plan import TurnPlanConfig, TurnPlanDecision


def test_real_plan_prefix_is_checked_and_replanned_at_most_once(monkeypatch):
    pair, calls, pairs, moves = object(), [], [], []

    def decide(env, *, raw_action, seed, capture_pair):
        assert raw_action == 1 and capture_pair
        calls.append(seed)
        if len(calls) == 1:
            return TurnPlanDecision(
                (1, 2), (b"original", b"anticipated"), pair=pair,
            )
        return TurnPlanDecision(
            (2, 2), (b"revealed", b"expected_after_replan"), pair=pair,
        )

    monkeypatch.setattr(turn_plan, "TurnPlanSearch", lambda *args, **kwargs: SimpleNamespace(
        should_search=lambda packet: True,
        decide=decide,
    ))
    monkeypatch.setattr(turn_plan, "public_signature", lambda packet: packet["signature"])
    arena = turn_plan.TurnPlanArena(
        (None, None), None, TrainingConfig(device="cpu"), [17], TurnPlanConfig(), 32,
        belief_retries=0, belief_temperature=0,
        pair_callback=lambda context, sample: pairs.append((context, sample)),
        move_callback=lambda context, request, row, action: moves.append((context, row, action)),
    )
    monkeypatch.setattr(arena, "_source", lambda row: None)
    monkeypatch.setattr(arena, "_advance_mirrors", lambda actions, active: None)
    request = {
        "agent_id": np.array([0]),
        "to_play": np.array([0]),
        "action_id": np.array([[1, 2]]),
        "action_mask": np.array([[True, True]]),
    }
    active = np.array([True])
    indices = np.array([0])
    for move, (seen, selected_row) in enumerate((
        (b"original", 0), (b"revealed", 1), (b"another_reveal", 0),
    )):
        monkeypatch.setattr(arena, "_checked_packet", lambda *args: {"signature": seen, "obs": {"turn": 0}})
        selected = np.array([0])
        arena.refine(request, active, selected, indices, np.array([move]))
        assert selected.tolist() == [selected_row]
        arena.advance(request, request["action_id"][0, selected], active)

    assert len(calls) == 2 and calls[0] != calls[1]
    assert len(pairs) == 2 and pairs[0][1] is pair
    assert moves == [({"map_seed": 17, "game_index": 0, "seat": 0, "moves": 1, "turn": 0}, 0, 2)]
    assert arena.stats["replans"] == 1
    assert arena.stats["observation_mismatches"] == 2
    assert arena.stats["turns_changed"] == 1


def test_turn_plan_arena_passes_diagnostic_context_separately_from_training_pairs(monkeypatch):
    recorded = []
    diagnostic = object()

    def decide(env, *, raw_action, seed, capture_pair, diagnostic_margin, diagnostic_third_turn_max_actions):
        assert raw_action == 1 and not capture_pair
        assert diagnostic_margin == 0.025 and diagnostic_third_turn_max_actions == 16
        return TurnPlanDecision(diagnostic=diagnostic)

    monkeypatch.setattr(turn_plan, "TurnPlanSearch", lambda *args, **kwargs: SimpleNamespace(decide=decide))
    arena = turn_plan.TurnPlanArena(
        (None, None), None, TrainingConfig(device="cpu"), [17], TurnPlanConfig(), 32,
        belief_retries=0, belief_temperature=0, diagnostic_third_turn_max_actions=16,
        diagnostic_callback=lambda context, sample: recorded.append((context, sample)),
    )
    context = {"map_seed": 17, "game_index": 0, "seat": 1, "moves": 4, "turn": 1}
    arena._attempt(0, None, context, 1)
    assert recorded == [(context, diagnostic)]
    assert not arena.pending[0]


@pytest.mark.parametrize("broken_tree", [False, True])
def test_turn_plan_benchmark_keeps_public_paired_comparison(monkeypatch, broken_tree):
    calls = []

    def run(*args, game_callback, **options):
        calls.append(options)
        if options["model_a_uses_mcts"] and broken_tree:
            return {"valid": False, "invalid_reason": "belief recovery failed"}
        for index, seed in enumerate(options["map_seeds"]):
            game_callback({
                "map_seed": seed,
                "model_a_player": index % 2,
                "score_a": 1.0 if "turn_plan" in options else 0.5,
                "truncated": False,
            })
        return {"valid": True}

    monkeypatch.setattr(mcts_benchmark, "evaluate_matches_pool", run)
    settings = TurnPlanConfig()
    report = mcts_benchmark.evaluate_turn_plan_benchmark(
        None, None, None, None, [17, 61], turn_plan=settings,
    )
    assert [options["model_a_uses_mcts"] for options in calls] == [False, True, False]
    assert [options.get("turn_plan") for options in calls] == [None, None, settings]
    assert all(not options["model_b_uses_mcts"] and not options["replace_failed_pairs"] for options in calls)
    assert all(options["map_seeds"] == (17, 17, 61, 61) for options in calls)
    assert report["turn_plan_vs_raw"]["valid"] and report["turn_plan_vs_raw"]["score_gain"] == 0.5
    assert report["mcts_vs_raw"]["valid"] != broken_tree
    assert "turn_plan_third_turn" not in report


def test_turn_plan_benchmark_compares_third_turn_on_the_same_maps_and_seats(monkeypatch):
    calls = []

    def run(*args, game_callback, **options):
        calls.append(options)
        if options["model_a_uses_mcts"]:
            return {"valid": False, "invalid_reason": "belief recovery failed"}
        configuration = options.get("turn_plan")
        use_third_turn = configuration is not None and configuration.third_turn_max_actions > 0
        for index, seed in enumerate(options["map_seeds"]):
            game_callback({
                "map_seed": seed,
                "model_a_player": index % 2,
                "score_a": 1.0 if use_third_turn else 0.5,
                "truncated": False,
            })
        return {"valid": True}

    monkeypatch.setattr(mcts_benchmark, "evaluate_matches_pool", run)
    timestamps = iter((0.0, 1.0, 1.0, 3.0, 3.0, 6.0, 6.0, 12.0))
    monkeypatch.setattr(mcts_benchmark, "perf_counter", lambda: next(timestamps))
    settings = TurnPlanConfig(third_turn_max_actions=16, third_turn_value_gap=0.1)
    report = mcts_benchmark.evaluate_turn_plan_benchmark(
        None, None, None, None, [17, 61], turn_plan=settings,
    )

    assert [options.get("turn_plan") for options in calls] == [
        None, None, replace(settings, third_turn_max_actions=0), settings,
    ]
    assert all(not options["model_b_uses_mcts"] and not options["replace_failed_pairs"] for options in calls)
    assert all(options["map_seeds"] == (17, 17, 61, 61) for options in calls)
    assert report["mcts_vs_raw"]["valid"] is False
    for baseline in ("raw", "turn_plan"):
        gain = report[f"turn_plan_third_turn_vs_{baseline}"]
        assert gain["valid"] and gain["terminal_score_gain"] == 0.5
        assert gain["terminal_paired_maps"] == 2
    gain = report["turn_plan_third_turn_vs_turn_plan"]
    assert gain["overhead_seconds"] == 3.0 and gain["elapsed_ratio"] == 2.0


@pytest.mark.parametrize("audit_only", [False, True])
def test_diagnostics_capture_is_routed_to_followup_arm(monkeypatch, audit_only):
    calls = []

    def run(*args, game_callback, **options):
        calls.append(options)
        for index, seed in enumerate(options["map_seeds"]):
            game_callback({"map_seed": seed, "model_a_player": index % 2, "score_a": 0.5, "truncated": False})
        return {"valid": True}

    monkeypatch.setattr(mcts_benchmark, "evaluate_matches_pool", run)
    evaluate = (mcts_benchmark.evaluate_turn_plan_diagnostics if audit_only else
                mcts_benchmark.evaluate_turn_plan_benchmark)
    plan = TurnPlanConfig(third_turn_max_actions=16)
    report = evaluate(
        None, None, TrainingConfig(), None, [17, 61], turn_plan=plan,
        diagnostics={"positions": 6, "repeats": 3, "temperature": 0.5, "max_actions": 1600, "margin": 0.025},
    )

    assert len(calls) == (1 if audit_only else 4)
    assert all("plan_diagnostic_callback" not in call for call in calls[:-1])
    assert calls[-1]["turn_plan"] == plan and not calls[-1]["model_a_uses_mcts"]
    assert calls[-1]["map_seeds"] == (17, 17, 61, 61)
    assert callable(calls[-1]["plan_diagnostic_callback"])
    assert report["turn_plan_diagnostics"]["status"] == "no_matching_positions"
    assert report["turn_plan_diagnostics"]["margin_below_threshold"] == 0.025
