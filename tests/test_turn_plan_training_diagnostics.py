import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from polybot.training.turn_plan_curriculum import TurnPlanCurriculum, _allocate_schedules


def test_training_diagnostics_reserve_separate_held_out_maps(tmp_path):
    settings = TurnPlanCurriculum(collection_maps=2, selection_maps=2, arena_maps=2, minimum_arena_maps=2)
    baseline, _, _ = _allocate_schedules(tmp_path / "baseline.sqlite", 100, 200, settings)
    database = tmp_path / "diagnostics.sqlite"
    enabled = replace(settings, diagnostic_maps=3)
    schedules, held_out, outside_selection = _allocate_schedules(database, 100, 200, enabled)

    assert {name: schedules[name] for name in baseline} == baseline
    diagnostic_maps = set(schedules["diagnostics"])
    assert len(diagnostic_maps) == 3
    assert diagnostic_maps <= set(held_out) & set(outside_selection)
    assert diagnostic_maps.isdisjoint(seed for maps in baseline.values() for seed in maps)

    next_maps, next_held_out, _ = _allocate_schedules(database, 100, 200, settings)
    assert diagnostic_maps <= set(next_held_out)
    assert diagnostic_maps.isdisjoint(seed for maps in next_maps.values() for seed in maps)


@pytest.mark.parametrize(("positions", "audit_error"), [(0, None), (2, None), (2, RuntimeError), (2, ValueError)])
def test_train_turn_plan_logs_enabled_post_round_audit(monkeypatch, tmp_path, positions, audit_error):
    path = Path(__file__).resolve().parents[1] / "scripts" / "train_turn_plan.py"
    monkeypatch.syspath_prepend(str(path.parent))
    spec = importlib.util.spec_from_file_location("turn_plan_training_diagnostic_test", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    calls = []
    diagnostic_maps = (313, 314)
    diagnostic = {"status": "complete", "selected_positions": 2, "completed_paired_repeats": 4,
                  "positions": [{"two_turn_gain": 0.045, "third_turn_gain": -0.02}]}

    def run_round(*args, **kwargs):
        calls.append("round")
        assert args[4].third_turn_max_actions == 0
        assert args[5].diagnostic_maps == (len(diagnostic_maps) if positions else 0)
        return {"maps": {"diagnostics": diagnostic_maps}, "policy_checkpoint": None, "value_checkpoint": None,
                "value_fit": {"reason": "insufficient_pairs"}, "replay_pairs": 0,
                "value_accepted": False, "policy_accepted": False}

    def evaluate(candidate, opponent, training, mcts, maps, *, turn_plan, diagnostics, **pool_options):
        calls.append("audit")
        assert maps == diagnostic_maps
        assert training.seed == maps[0]
        assert turn_plan.third_turn_max_actions == 16
        assert diagnostics["positions"] == 2
        if audit_error:
            raise audit_error("simulation failed")
        return {"turn_plan_third_turn": {"valid": True}, "turn_plan_diagnostics": diagnostic}

    monkeypatch.setattr(script, "load_model", lambda path, device: (object(), None))
    monkeypatch.setattr(script.torch, "set_num_threads", lambda count: None)
    monkeypatch.setattr(script, "run_turn_plan_round", run_round)
    monkeypatch.setattr(script, "evaluate_turn_plan_diagnostics", evaluate)
    monkeypatch.setattr(sys, "argv", [str(path), "--model-in", "incumbent.pt", "--opponent", "opponent.pt",
                                     "--device", "cpu", "--checkpoint-dir", str(tmp_path / "models"),
                                     "--replay-dir", str(tmp_path / "replay"), "--project", str(tmp_path),
                                     "--evaluation-seed", "100", "--turn-plan-diagnostic-positions", str(positions),
                                     "--turn-plan-diagnostic-maps", "2", "--rounds", "2" if audit_error else "1"])

    script.main()

    expected_calls = ["round", "audit"] if positions else ["round"]
    assert calls == expected_calls * (2 if audit_error else 1)
    run_directory = tmp_path / "turn_plan" / "train"
    report = json.loads((run_directory / "round_001" / "summary.json").read_text(encoding="utf-8"))
    assert not report["value_accepted"] and not report["policy_accepted"]
    summary = json.loads((run_directory / "summary.json").read_text(encoding="utf-8"))
    assert summary["incumbent"] == "incumbent.pt"
    if audit_error:
        failure = {"status": "audit_failed", "selected_positions": 0, "completed_paired_repeats": 0,
                   "positions": [], "error": f"{audit_error.__name__}: simulation failed"}
        assert report["turn_plan_diagnostics"] == failure
        second_report = json.loads((run_directory / "round_002" / "summary.json").read_text(encoding="utf-8"))
        assert second_report["turn_plan_diagnostics"] == failure
    elif positions:
        assert report["turn_plan_diagnostics"] == diagnostic
        assert summary["rounds"][0]["diagnostic"]["completed_paired_repeats"] == 4
    else:
        assert "turn_plan_diagnostics" not in report
        assert "diagnostic" not in summary["rounds"][0]
