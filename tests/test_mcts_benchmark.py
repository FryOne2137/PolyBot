from dataclasses import replace

import numpy as np
import pytest

from polybot.config import MCTSConfig
from polybot.evaluation import mcts_benchmark
from polybot.planning.turn_reply import TurnReplyConfig


def _game(seed, seat, score, *, truncated=False):
    return {
        "map_seed": seed,
        "model_a_player": seat,
        "score_a": score,
        "truncated": int(truncated),
    }


def test_search_gain_is_paired_by_map_and_seat():
    raw = [_game(17, 0, 0), _game(17, 1, 0.5), _game(23, 0, 1), _game(23, 1, 0)]
    search = [_game(23, 1, 0.5, truncated=True), _game(23, 0, 0), _game(17, 1, 1), _game(17, 0, 1)]
    valid = {"valid": True}

    report = mcts_benchmark.paired_search_gain((17, 23), valid, valid, raw, search)

    assert report["valid"]
    assert report["score_gain"] == pytest.approx(0.25)
    assert report["terminal_paired_maps"] == 1
    assert [pair["gain"] for pair in report["paired_maps"]] == [0.75, -0.25]


def test_search_gain_rejects_missing_or_duplicate_seats():
    raw = [_game(17, 0, 1), _game(17, 1, 0)]
    search = [_game(17, 0, 1), _game(17, 0, 1)]
    valid = {"valid": True}

    report = mcts_benchmark.paired_search_gain((17,), valid, valid, raw, search)

    assert not report["valid"]
    assert report["score_gain"] is None


def test_benchmark_uses_same_schedule_opponent_and_no_replacements(monkeypatch):
    calls = []

    def run(*args, game_callback, **options):
        calls.append(options)
        for index, seed in enumerate(options["map_seeds"]):
            game_callback(_game(seed, index % 2, 0.5))
        return {"valid": True}

    monkeypatch.setattr(mcts_benchmark, "evaluate_matches_pool", run)
    report = mcts_benchmark.evaluate_mcts_search_gain(None, None, None, None, (17, 23))

    assert report["valid"]
    assert calls == [
        {"model_a_uses_mcts": False, "model_b_uses_mcts": False, "map_seeds": (17, 17, 23, 23), "replace_failed_pairs": False},
        {"model_b_uses_mcts": False, "map_seeds": (17, 17, 23, 23), "replace_failed_pairs": False},
    ]


def test_native_budget_benchmark_compares_fixed_arms_with_paired_terminal_gains(monkeypatch):
    calls = []

    def run(model_a, model_b, training, mcts, games, *, game_callback, **options):
        calls.append((mcts.simulations, mcts.particles, games, options))
        for index, seed in enumerate(options["map_seeds"]):
            truncated = mcts.particles == 4 and mcts.simulations == 32 and index == 0
            score = 0.5
            if options["model_a_uses_mcts"] and not truncated:
                score = 1.0 if seed == 23 else 0.0
            game_callback(_game(seed, index % 2, score, truncated=truncated))
        return {"valid": True}

    monkeypatch.setattr(mcts_benchmark, "evaluate_matches_pool", run)
    clock = iter((0, 3, 5, 11, 12, 21, 22, 34))
    monkeypatch.setattr(mcts_benchmark, "perf_counter", lambda: next(clock))
    report = mcts_benchmark.evaluate_mcts_budget(
        None, None, None, MCTSConfig(simulations=7, particles=1), (17, 23), leaf_value_scale=0.25,
    )

    assert report["valid"]
    assert [(simulations, particles) for simulations, particles, _, _ in calls] == [
        (7, 1), (32, 4), (32, 2), (64, 4),
    ]
    assert [options["model_a_uses_mcts"] for *_, options in calls] == [False, True, True, True]
    for _, _, games, options in calls:
        assert games == 4
        assert options["map_seeds"] == (17, 17, 23, 23)
        assert options["model_b_uses_mcts"] is options["replace_failed_pairs"] is False
        assert options["leaf_value_scale"] == options["opponent_leaf_value_scale"] == 0.25
    assert report["arms"]["mcts_32_4"]["terminal_games"] == 3
    assert report["comparisons_vs_raw"]["mcts_32_4"]["score_gain"] == 0.125
    assert report["comparisons_vs_raw"]["mcts_32_4"]["terminal_paired_maps"] == 1
    assert report["comparisons_vs_raw"]["mcts_32_4"]["terminal_score_gain"] == 0.5
    assert report["comparisons_vs_raw"]["mcts_32_2"]["terminal_paired_maps"] == 2
    assert report["comparisons_vs_raw"]["mcts_32_2"]["terminal_score_gain"] == 0.0
    assert report["common_terminal_map_seeds"] == [23]
    for comparison in report["comparisons_vs_raw"].values():
        assert comparison["common_terminal_score_gain"] == 0.5
    assert report["comparisons_vs_raw"]["mcts_64_4"]["elapsed_ratio_vs_raw"] == 4.0


def test_native_budget_benchmark_retains_valid_comparison_if_one_budget_fails(monkeypatch):
    calls = []

    def run(model_a, model_b, training, mcts, games, *, game_callback, **options):
        calls.append(mcts.simulations)
        if mcts.simulations == 2:
            return {"valid": False, "invalid_reason": "belief recovery failed"}
        for index, seed in enumerate(options["map_seeds"]):
            game_callback(_game(seed, index % 2, 0.5))
        return {"valid": True}

    monkeypatch.setattr(mcts_benchmark, "evaluate_matches_pool", run)
    report = mcts_benchmark.evaluate_mcts_budget(
        None, None, None, MCTSConfig(), (17,),
        budgets=((2, 1), (2, 1), (4, 1)),
    )

    assert calls == [128, 2, 4]
    assert not report["valid"]
    assert report["common_terminal_map_seeds"] == []
    assert report["comparisons_vs_raw"]["mcts_2_1"]["invalid_reason"] == "belief recovery failed"
    assert report["comparisons_vs_raw"]["mcts_2_1"]["terminal_score_gain"] is None
    assert report["comparisons_vs_raw"]["mcts_2_1"]["elapsed_ratio_vs_raw"] is None
    assert report["comparisons_vs_raw"]["mcts_4_1"]["terminal_score_gain"] == 0.0


def test_native_budget_benchmark_keeps_common_terminal_maps_after_skipping_a_pair(monkeypatch):
    def run(model_a, model_b, training, mcts, games, *, game_callback, **options):
        searches = options["model_a_uses_mcts"]
        skips_pair = searches and mcts.particles == 2
        assert not options["replace_failed_pairs"]
        if searches:
            assert options["skip_failed_fixed_pairs"]
        for index, seed in enumerate(options["map_seeds"]):
            if skips_pair and seed == 17:
                continue
            truncated = searches and mcts.simulations == 64 and index == 2
            score = 0.5 if not searches or seed == 47 else float(mcts.simulations != 64)
            game_callback(_game(seed, index % 2, score, truncated=truncated))
        return {"valid": not skips_pair, "partial_evaluation": skips_pair}

    monkeypatch.setattr(mcts_benchmark, "evaluate_matches_pool", run)
    report = mcts_benchmark.evaluate_mcts_budget(
        None, None, None, MCTSConfig(), (17, 23, 31, 47),
    )

    assert not report["valid"]
    assert report["common_terminal_map_seeds"] == [31, 47]
    assert report["common_terminal_games_per_arm"] == 4
    assert report["arms"]["mcts_32_2"]["terminal_games"] == 6
    comparisons = report["comparisons_vs_raw"]
    assert comparisons["mcts_32_2"]["score_gain"] is None
    assert comparisons["mcts_32_2"]["common_terminal_score_gain"] == 0.25
    assert comparisons["mcts_64_4"]["common_terminal_score_gain"] == -0.25


def test_native_budget_benchmark_rejects_differing_leaf_scales():
    with pytest.raises(ValueError, match="same leaf value scale"):
        mcts_benchmark.evaluate_mcts_budget(
            None, None, None, MCTSConfig(), (17,), leaf_value_scale=0.0, opponent_leaf_value_scale=1.0,
        )


def test_turn_reply_benchmark_changes_only_candidate_search(monkeypatch):
    settings = TurnReplyConfig()
    model_a, model_b, training, mcts = (object() for _ in range(4))
    clock = iter((0.0, 2.0, 2.1, 5.1))
    calls = []

    def run(*args, game_callback, model_a_label, **options):
        assert args == (model_a, model_b, training, mcts, 4)
        calls.append(options)
        experimental = "turn_reply" in options
        scores = (1.0, 0.0, 0.5, 1.0) if experimental else (0.0, 0.0, 0.5, 1.0)
        for index, (seed, score) in enumerate(zip(options["map_seeds"], scores, strict=True)):
            game_callback(_game(seed, index % 2, score, truncated=experimental and index == 2))
        return {"valid": True}

    monkeypatch.setattr(mcts_benchmark, "evaluate_matches_pool", run)
    monkeypatch.setattr(mcts_benchmark, "perf_counter", lambda: next(clock))
    report = mcts_benchmark.evaluate_mcts_turn_reply(
        model_a, model_b, training, mcts, (17, 23), turn_reply=settings,
        leaf_value_scale=0.0, opponent_leaf_value_scale=1.0, max_envs=4, model_b_label="flat",
    )

    shared_options = {
        "model_a_uses_mcts": True, "model_b_uses_mcts": False,
        "map_seeds": (17, 17, 23, 23), "replace_failed_pairs": False,
        "leaf_value_scale": 0.0, "opponent_leaf_value_scale": 1.0,
        "max_envs": 4, "model_b_label": "flat",
    }
    assert calls == [shared_options, {**shared_options, "turn_reply": settings}]
    assert report["valid"]
    assert report["score_gain"] == 0.25
    assert report["terminal_paired_maps"] == 1
    assert report["terminal_score_gain"] == 0.5
    assert report["paired_maps"][0]["baseline_score"] == 0.0
    assert report["paired_maps"][0]["turn_reply_score"] == 0.5
    assert report["baseline"]["elapsed_seconds"] == pytest.approx(2.0)
    assert report["turn_reply"]["elapsed_seconds"] == pytest.approx(3.0)
    assert report["overhead_seconds"] == pytest.approx(1.0)
    assert report["elapsed_ratio"] == pytest.approx(1.5)
    assert report["baseline"]["terminal_draws"] == 1
    assert report["turn_reply"]["terminal_draws"] == 0
    assert report["turn_reply"]["truncated_games"] == 1
    assert "turn_followup" not in report
    assert "terminal_map_seeds" not in report


def test_turn_reply_benchmark_marks_failed_search_invalid(monkeypatch):
    def run(*args, game_callback, **options):
        if "turn_reply" in options:
            return {"valid": False, "invalid_reason": "belief recovery exhausted"}
        game_callback(_game(17, 0, 1.0))
        game_callback(_game(17, 1, 0.0))
        return {"valid": True}

    monkeypatch.setattr(mcts_benchmark, "evaluate_matches_pool", run)
    report = mcts_benchmark.evaluate_mcts_turn_reply(None, None, None, None, (17,), turn_reply=TurnReplyConfig())

    assert not report["valid"]
    assert report["invalid_reason"] == "belief recovery exhausted"
    assert report["score_gain"] is None
    assert report["terminal_score_gain"] is None
    assert report["paired_maps"] == []


def test_turn_followup_benchmark_uses_same_three_way_terminal_maps(monkeypatch):
    settings = TurnReplyConfig(particles=2, turn_interval=5, third_turn_max_actions=12)
    clock = iter((0.0, 2.0, 2.0, 5.0, 5.0, 11.0))
    calls = []

    def run(*args, game_callback, model_a_label, **options):
        config = options.get("turn_reply")
        calls.append(options)
        if config is None:
            scores = (0.5, 0, 1, 1, 0, 0, 0.5, 0.5)
            capped = 0
        elif config.third_turn_max_actions == 0:
            scores = (0, 0, 0.5, 0, 1, 1, 0, 0)
            capped = 2
        else:
            scores = (1, 1, 1, 1, 0.5, 0, 1, 1)
            capped = 4
        assert args[-1] == len(options["map_seeds"])
        for index, (seed, score) in enumerate(zip(options["map_seeds"], scores, strict=True)):
            game_callback(_game(seed, index % 2, score, truncated=index == capped))
        return {"valid": True}

    monkeypatch.setattr(mcts_benchmark, "evaluate_matches_pool", run)
    monkeypatch.setattr(mcts_benchmark, "perf_counter", lambda: next(clock))
    report = mcts_benchmark.evaluate_mcts_turn_reply(
        None, None, None, None, (17, 23, 31, 47), turn_reply=settings,
        leaf_value_scale=0.0, opponent_leaf_value_scale=1.0,
    )

    assert calls == [
        {
            "model_a_uses_mcts": True, "model_b_uses_mcts": False,
            "map_seeds": (17, 17, 23, 23, 31, 31, 47, 47), "replace_failed_pairs": False,
            "leaf_value_scale": 0.0, "opponent_leaf_value_scale": 1.0,
        },
        {**calls[0], "turn_reply": replace(settings, third_turn_max_actions=0)},
        {**calls[0], "turn_reply": settings},
    ]
    assert calls[2]["turn_reply"] is settings
    assert report["turn_followup"]["elapsed_seconds"] == 6.0
    assert report["turn_followup"]["truncated_games"] == 1

    vs_baseline = report["turn_followup_vs_baseline"]
    vs_reply = report["turn_followup_vs_turn_reply"]
    for comparison in (report, vs_baseline, vs_reply):
        assert comparison["valid"]
        assert comparison["terminal_paired_maps"] == 1
        assert comparison["terminal_map_seeds"] == [47]
    assert report["score_gain"] == -0.125
    assert report["terminal_score_gain"] == -0.5
    assert vs_baseline["score_gain"] == 0.375
    assert vs_baseline["terminal_score_gain"] == 0.5
    assert vs_baseline["overhead_seconds"] == 4.0
    assert vs_baseline["elapsed_ratio"] == 3.0
    assert vs_reply["score_gain"] == 0.5
    assert vs_reply["terminal_score_gain"] == 1.0
    assert vs_reply["overhead_seconds"] == 3.0
    assert vs_reply["elapsed_ratio"] == 2.0


def test_turn_reply_includes_raw_control_on_the_same_maps_and_seats(monkeypatch):
    settings = TurnReplyConfig(third_turn_max_actions=12)
    schedule = (17, 23, 31)
    paired_seeds = (17, 17, 23, 23, 31, 31)
    calls = []
    clock = iter((0.0, 1.0, 1.0, 3.0, 3.0, 7.0, 7.0, 13.0))

    def run(*args, game_callback, model_a_label, **options):
        calls.append(options)
        index = len(calls) - 1
        scores = (
            (0.5, 0, 0, 1, 0, 1),
            (0, 0, 1, 1, 0, 0),
            (0, 0.5, 1, 0.5, 1, 0),
            (1, 1, 0.5, 1, 1, 1),
        )[index]
        for seat_index, (seed, score) in enumerate(zip(options["map_seeds"], scores, strict=True)):
            truncated = (index, seat_index) in {(0, 0), (2, 3)}
            game_callback(_game(seed, seat_index % 2, score, truncated=truncated))
        result = {"valid": True}
        if index == 3:
            result.update(turn_reply_third_turn_scored=4, turn_reply_third_turn_changed_moves=1)
        return result

    monkeypatch.setattr(mcts_benchmark, "evaluate_matches_pool", run)
    monkeypatch.setattr(mcts_benchmark, "perf_counter", lambda: next(clock))
    report = mcts_benchmark.evaluate_mcts_turn_reply(
        None, None, None, None, schedule, turn_reply=settings, include_raw=True,
        leaf_value_scale=0.0, opponent_leaf_value_scale=1.0,
    )

    assert [call["model_a_uses_mcts"] for call in calls] == [False, True, True, True]
    assert [call.get("turn_reply") for call in calls] == [
        None, None, replace(settings, third_turn_max_actions=0), settings,
    ]
    for call in calls:
        assert not call["model_b_uses_mcts"]
        assert not call["replace_failed_pairs"]
        assert call["map_seeds"] == paired_seeds
        assert call["leaf_value_scale"] == 0.0
        assert call["opponent_leaf_value_scale"] == 1.0

    assert report["raw"]["terminal_games"] == 5
    assert report["raw"]["terminal_wins"] == 2
    assert report["raw"]["elapsed_seconds"] == 1.0
    assert report["turn_followup"]["turn_reply_third_turn_scored"] == 4
    assert report["turn_followup"]["turn_reply_third_turn_changed_moves"] == 1
    for key, gain in (
        ("baseline_vs_raw", -0.5), ("turn_reply_vs_raw", 0.0), ("turn_followup_vs_raw", 0.5),
    ):
        comparison = report[key]
        assert comparison["valid"]
        assert comparison["map_seeds"] == list(schedule)
        assert comparison["planned_games_per_arm"] == len(paired_seeds)
        assert comparison["terminal_map_seeds"] == [31]
        assert comparison["terminal_score_gain"] == gain


@pytest.mark.parametrize("return_invalid", (False, True))
@pytest.mark.parametrize("include_raw", (False, True))
def test_turn_followup_benchmark_rejects_an_incomplete_arm(monkeypatch, return_invalid, include_raw):
    def run(*args, game_callback, **options):
        config = options.get("turn_reply")
        followup = config is not None and config.third_turn_max_actions > 0
        if followup and return_invalid:
            return {"valid": False, "invalid_reason": "belief recovery exhausted"}
        game_callback(_game(17, 0, float(options["model_a_uses_mcts"])))
        game_callback(_game(17, 0 if followup else 1, 0.0))
        return {"valid": True}

    monkeypatch.setattr(mcts_benchmark, "evaluate_matches_pool", run)
    report = mcts_benchmark.evaluate_mcts_turn_reply(
        None, None, None, None, (17,), turn_reply=TurnReplyConfig(third_turn_max_actions=12),
        include_raw=include_raw,
    )

    expected_reason = (
        "belief recovery exhausted" if return_invalid
        else "benchmark arms did not complete the same map and seat schedule"
    )
    for comparison in (report, report["turn_followup_vs_baseline"], report["turn_followup_vs_turn_reply"]):
        assert not comparison["valid"]
        assert comparison["invalid_reason"] == expected_reason
        assert comparison["score_gain"] is None
        assert comparison["terminal_score_gain"] is None
        assert comparison["terminal_map_seeds"] == []

    if include_raw:
        for name in ("baseline_vs_raw", "turn_reply_vs_raw"):
            comparison = report[name]
            assert comparison["valid"]
            assert comparison["map_seeds"] == [17]
            assert comparison["planned_games_per_arm"] == 2
            assert comparison["terminal_paired_maps"] == 1
            assert comparison["score_gain"] == comparison["terminal_score_gain"] == 0.5
        assert not report["turn_followup_vs_raw"]["valid"]
        assert report["turn_followup_vs_raw"]["score_gain"] is None


def test_simulated_opponent_view_is_built_from_sampled_entities():
    from PolyEnv import Bardur, GameEnv, Imperius, SelfPlayPool

    if not hasattr(SelfPlayPool, "submit_actor_beliefs"):
        pytest.skip("requires the native actor-only PolyEnv patch")
    env = GameEnv(seed=2137, players=(Bardur, Imperius), map_size=11)
    root = env.model_request_numpy()
    observed = root["map_tokens"]
    hypothetical = env.full_map_numpy()
    hypothetical[:, 0] = observed[:, 0]
    hypothetical[observed[:, 0] == 1] = observed[observed[:, 0] == 1]

    world = env.make_belief_env(np.ascontiguousarray(hypothetical))
    np.testing.assert_array_equal(world.model_request_numpy()["map_tokens"], observed)
    actions = world.model_request_numpy()["actions"]
    end_turn = int(actions["action_id"][actions["type_id"] == 3][0])
    assert world.step_fast(end_turn)[0]

    response = world.model_request_numpy()
    assert world.current_player() != env.current_player()
    assert (response["map_tokens"][:, 0] == 1).any()
    assert (response["actions"]["type_id"] != 3).any()
