import json
from dataclasses import asdict
from pathlib import Path

import pytest
import torch


@pytest.mark.parametrize("three_turn", [False, True])
def test_native_policy_cli_logs_incumbent_and_keeps_replay_across_rounds(tmp_path, monkeypatch, capsys, three_turn):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    import train_mcts_policy as script

    candidate, opponent = torch.nn.Linear(2, 1), torch.nn.Linear(2, 1)
    monkeypatch.setattr(script, "load_model", lambda path, device: (
        (candidate if path.stem == "incumbent" else opponent), None,
    ))
    monkeypatch.setattr(script.torch, "set_num_threads", lambda *_: None)
    monkeypatch.setattr(script, "value_replay_identity", lambda *args, **kwargs: {"feature_width": 2})
    calls = []

    def run_round(model, frozen, training, mcts, settings, *, evaluation_seed, seed_ledger, run_directory,
                  replay_directory, replay_identity, pool_options, checkpoint_path):
        assert model is candidate and frozen is opponent
        assert not model.training and not frozen.training
        assert all(not parameter.requires_grad for parameter in frozen.parameters())
        assert (mcts.simulations, mcts.particles) == ((64, 2) if three_turn else (16, 4))
        assert mcts.search_top_actions == 5
        assert pool_options["leaf_value_scale"] == pool_options["opponent_leaf_value_scale"] == 0.125
        if three_turn:
            config = pool_options["verified_turn_reply"]
            assert replay_identity["pool"]["verified_turn_reply"] == asdict(config)
            assert (config.max_reply_actions, config.max_next_turn_actions, config.min_gain) == (70, 40, 0.05)
            assert settings.rollout_batch_size == 16 and pool_options["max_envs"] == 4
            assert "rollout_batch_size" not in replay_identity and "rollout_batch_size" not in pool_options
        else:
            assert "verified_turn_reply" not in replay_identity["pool"]
        assert seed_ledger == (tmp_path / "replay" / "maps.sqlite").resolve()
        assert replay_directory == seed_ledger.parent
        assert replay_identity["candidate"] == script.model_fingerprint(candidate)
        calls.append((training.seed, evaluation_seed, checkpoint_path))
        accepted = len(calls) == 2
        report = {"policy_accepted": accepted, "policy_checkpoint": str(checkpoint_path) if accepted else None,
                  "reason": "arena_passed" if accepted else "insufficient_verified_moves"}
        if three_turn:
            report["collection"] = {"arena_chunks": [{
                "three_turn_attempted_roots": 4, "three_turn_scored_roots": 3, "three_turn_changed_moves": 2,
            }], "targets": 1}
        if accepted:
            report["policy_arena"] = {
                "valid": True, "terminal_maps": [11, 12], "failed_comparisons": [],
                "terminal_scores": {"old_raw": 0.25, "old_mcts": 0.5, "new_raw": 0.5, "new_mcts": 1.0},
            }
        return report

    monkeypatch.setattr(script, "run_mcts_policy_round", run_round)
    args = [
        "--model-in", "incumbent.pt", "--opponent", "opponent.pt", "--device", "cpu",
        "--checkpoint-dir", str(tmp_path / "models"), "--replay-dir", str(tmp_path / "replay"),
        "--project", str(tmp_path), "--seed", "101", "--evaluation-seed", "201", "--rounds", "2",
        "--search-top-actions", "5", "--value-scale", "0.125",
    ]
    if three_turn:
        args.extend(("--three-turn", "--three-turn-reply-max-actions", "70", "--three-turn-next-max-actions", "40",
                     "--rollout-batch-size", "16"))
    else:
        args.extend(("--simulations", "16"))
    script.main(args)

    assert [row[:2] for row in calls] == [(101, 201), (101 + 10_000_019, 201 + 20_000_033)]
    assert calls[0][2] != calls[1][2]
    report = json.loads((tmp_path / "mcts_policy" / "train" / "summary.json").read_text(encoding="utf-8"))
    assert report["rounds"][0]["incumbent"] == "incumbent.pt"
    assert report["rounds"][0]["reason"] == "insufficient_verified_moves"
    assert report["rounds"][1]["policy_accepted"]
    assert report["incumbent"] == str(calls[1][2])
    output = capsys.readouterr().out
    assert ("MCTS policy arena | maps=2 | old_raw=0.2500 | old_mcts=0.5000 | new_raw=0.5000 | "
            "new_mcts=1.0000 | failed=none") in output
    if three_turn:
        assert "MCTS three-turn | attempted=4 | completed=3 | selected=2 | verified=1" in output
        assert report["verified_turn_reply"]["max_next_turn_actions"] == 40
