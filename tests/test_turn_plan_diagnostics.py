import json
from types import SimpleNamespace

import torch

from polybot.evaluation import turn_plan_diagnostics as diagnostics
from polybot.training.turn_plan_value import _rollout_rng_seeds


def _capture(collector, map_seed, kind, gain, *, raw_terminal=None, third_turn_gap=-0.1, shadow=True):
    raw = SimpleNamespace(terminal=raw_terminal, actions_taken=8)
    alternative = SimpleNamespace(terminal=None, actions_taken=9)
    pair = SimpleNamespace(player=1, turn=8, raw=raw, alternative=alternative)
    horizon = SimpleNamespace(
        hypothesis_id="detached", two_turn_scores=(0.0, gain), two_turn_gain=gain,
        third_turn_scores=(0.0, third_turn_gap), third_turn_gain=third_turn_gap, third_turn_shadow=shadow,
    )
    diagnostic = SimpleNamespace(
        pair=pair, kind=kind, reason="raw_preferred", seed=613, hypotheses=(horizon,),
        raw_actions=(1,), alternative_actions=(2,), min_gain=0.05, value_scale=0.25,
    )
    collector.capture({"map_seed": map_seed, "game_index": 0, "seat": 1, "moves": 13}, diagnostic)


def test_diagnostics_reserve_a_veto_and_keep_closest_misses(monkeypatch):
    collector = diagnostics.TurnPlanDiagnosticCollector(positions=3, repeats=1)
    for seed, kind, gain in (
        (12, "third_turn_veto", 0.06),
        (13, "third_turn_veto", 0.08), (14, "below_threshold", 0.049),
        (15, "below_threshold", 0.046), (16, "below_threshold", 0.03),
    ):
        _capture(collector, seed, kind, gain)
    _capture(collector, 11, "below_threshold", 0.01, third_turn_gap=0.049, shadow=False)

    def rollout(models, jobs, **kwargs):
        assert {job[0][0] for job in jobs} == {12, 14, 15}
        assert len(jobs) == 6
        return {(key, branch, repeat): float(branch) for key, branch, repeat, _ in jobs}

    monkeypatch.setattr(diagnostics, "_rollout_values", rollout)
    model = torch.nn.Linear(1, 1)
    report = collector.report(model, model, SimpleNamespace(seed=14, max_moves=1600), visible_action_history=32)
    assert [row["map_seed"] for row in report["positions"]] == [12, 14, 15]
    assert report["selected_by_kind"] == {"third_turn_veto": 1, "below_threshold": 2}
    assert report["seen_by_kind"] == {"third_turn_veto": 2, "below_threshold": 4}
    assert report["status"] == "complete"
    assert report["initial_hypothesis_preference"]["two_turn"]["agree"] == 3
    assert report["initial_hypothesis_preference"]["third_turn"]["disagree"] == 3


def test_diagnostic_reports_paired_terminal_scores_seeds_and_incomplete_repeats(monkeypatch):
    collector = diagnostics.TurnPlanDiagnosticCollector(positions=1, repeats=3)
    _capture(collector, 81, "third_turn_veto", 0.06, raw_terminal=0.0)
    key = 81, 0, 1, 13
    candidate, opponent = torch.nn.Linear(1, 1), torch.nn.Linear(1, 1).eval()

    def rollout(models, jobs, **kwargs):
        assert models == (candidate, opponent)
        assert all(not model.training for model in models)
        assert [(job[0], job[1], job[2]) for job in jobs] == [(key, 1, repeat) for repeat in range(3)]
        assert kwargs["match_max_moves"] == 1600
        return {(key, 1, 0): 1.0, (key, 1, 1): 0.0}

    monkeypatch.setattr(diagnostics, "_rollout_values", rollout)
    report = collector.report(candidate, opponent, SimpleNamespace(seed=14, max_moves=1600), visible_action_history=32)
    json.dumps(report, allow_nan=False)
    assert report["status"] == "partial"
    assert report["completed_paired_repeats"] == 2
    assert report["planned_paired_repeats"] == 3
    row, = report["positions"]
    assert row["hypotheses"][0]["two_turn_gap"] == 0.06
    assert row["hypotheses"][0]["third_turn_gap"] == -0.1
    expected_seeds = [str(seed) for seed in _rollout_rng_seeds(int(report["rollout_root_seed"]), key, 0)]
    assert row["rollouts"][0] == {"repeat": 0, "seat_seeds": expected_seeds,
                                   "raw_outcome": 0.0, "alternative_outcome": 1.0, "gap": 1.0}
    assert row["rollouts"][2]["alternative_outcome"] is None
    assert row["rollouts"][2]["gap"] is None
    assert row["mean_terminal_gap"] == 0.5
    assert row["outcomes"] == {"raw_better": 0, "alternative_better": 1, "same_result": 1}
    assert candidate.training and not opponent.training


def test_diagnostic_distinguishes_empty_samples_and_continuation_failure(monkeypatch):
    collector = diagnostics.TurnPlanDiagnosticCollector(positions=1, repeats=1)
    training = SimpleNamespace(seed=14, max_moves=1600)
    assert collector.report(None, None, training, visible_action_history=32)["status"] == "no_matching_positions"
    _capture(collector, 91, "below_threshold", 0.045)

    def rollout(*args, **kwargs):
        raise RuntimeError("replaying the detached turn plan changed its leaf")

    monkeypatch.setattr(diagnostics, "_rollout_values", rollout)
    model = torch.nn.Linear(1, 1)
    report = collector.report(model, model, training, visible_action_history=32)
    assert report["status"] == "continuation_failed"
    assert report["completed_paired_repeats"] == 0
    assert report["positions"][0]["mean_terminal_gap"] is None
    assert "changed its leaf" in report["error"]
    assert model.training
