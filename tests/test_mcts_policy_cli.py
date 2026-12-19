import json
from pathlib import Path

import pytest
import torch


@pytest.mark.parametrize(("three_turn", "fit_args", "attempts", "screen_maps"), [
    (False, (), 1, 8),
    (True, (), 2, 8),
    (True, ("--policy-fit-attempts", "1", "--candidate-screen-maps", "6"), 1, 6),
    (True, ("--completed-plan-targets", "--three-turn-require-particle-agreement"), 2, 8),
])
def test_native_policy_cli_logs_incumbent_and_keeps_replay_across_rounds(
    tmp_path, monkeypatch, capsys, three_turn, fit_args, attempts, screen_maps,
):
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
    completed_plans = "--completed-plan-targets" in fit_args
    next_actions = 0 if completed_plans else 40

    def run_round(model, frozen, training, mcts, settings, *, evaluation_seed, seed_ledger, run_directory,
                  replay_directory, replay_identity, pool_options, checkpoint_path):
        assert model is candidate and frozen is opponent
        assert not model.training and not frozen.training
        assert all(not parameter.requires_grad for parameter in frozen.parameters())
        assert (mcts.simulations, mcts.particles) == ((64, 2) if three_turn else (16, 4))
        assert mcts.search_top_actions == 5
        assert pool_options["leaf_value_scale"] == pool_options["opponent_leaf_value_scale"] == 0.125
        assert settings.policy_fit_attempts == attempts
        assert settings.candidate_screen_maps == screen_maps
        assert "policy_fit_attempts" not in replay_identity and "candidate_screen_maps" not in replay_identity
        if three_turn:
            config = pool_options["verified_turn_reply"]
            expected_config = {
                "max_reply_actions": 70, "max_next_turn_actions": next_actions, "min_gain": 0.05,
            }
            if completed_plans:
                expected_config["require_particle_agreement"] = True
            assert replay_identity["pool"]["verified_turn_reply"] == expected_config
            assert config.max_next_turn_actions == next_actions
            assert settings.completed_plan_targets == config.require_particle_agreement == completed_plans
            assert settings.rollout_batch_size == 16 and pool_options["max_envs"] == 4
            assert "rollout_batch_size" not in replay_identity and "rollout_batch_size" not in pool_options
            assert settings.rollout_max_repeats == 6 and settings.rollout_tie_extension_fraction == 0.5
            assert settings.adaptive_rollouts_enabled
            assert "rollout_max_repeats" not in replay_identity and "rollout_tie_extension_fraction" not in replay_identity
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
            }], "targets": 1, "adaptive_rollouts": {
                "enabled": True, "initial_repeats": 3, "max_repeats": 6,
                "extended_pairs": 1, "informative_pairs_extended": 0,
                "incomplete_pairs_extended": 0, "tied_pairs_extended": 1,
                "initial_targets": 0, "verified_targets": 1, "rescued_targets": 1,
                "dropped_targets": 0, "reversed_targets": 0,
            }, "preference_weights": {"mean": 0.25, "median": 0.25, "min": 0.25, "max": 0.25}}
        if accepted:
            if attempts > 1:
                report["candidate_selection"] = {
                    "selected_variant": "fit_001_value", "selected_gain": 0.1, "variants": [{"name": "fit_001_value"}],
                }
            report["policy_arena"] = {
                "valid": True, "terminal_maps": [11, 12], "failed_comparisons": [],
                "planned_maps": 2, "minimum_terminal_maps": 2,
                "terminal_scores": {"old_raw": 0.25, "old_mcts": 0.5, "new_raw": 0.5, "new_mcts": 1.0},
            }
        return report

    monkeypatch.setattr(script, "run_mcts_policy_round", run_round)
    args = [
        "--model-in", "incumbent.pt", "--opponent", "opponent.pt", "--device", "cpu",
        "--checkpoint-dir", str(tmp_path / "models"), "--replay-dir", str(tmp_path / "replay"),
        "--project", str(tmp_path), "--seed", "101", "--evaluation-seed", "201", "--rounds", "2",
        "--search-top-actions", "5", "--value-scale", "0.125", *fit_args,
    ]
    if three_turn:
        args.extend(("--three-turn", "--three-turn-reply-max-actions", "70", "--three-turn-next-max-actions", str(next_actions),
                     "--rollout-batch-size", "16", "--rollout-max-repeats", "6",
                     "--rollout-tie-extension-fraction", "0.5"))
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
    if attempts > 1:
        assert report["rounds"][1]["selected_variant"] == "fit_001_value"
        assert report["rounds"][1]["selected_gain"] == 0.1
        assert report["rounds"][1]["candidate_variants"] == 1
    output = capsys.readouterr().out
    assert ("MCTS policy arena | maps=2/2 | required=2 | old_raw=0.2500 | old_mcts=0.5000 | new_raw=0.5000 | "
            "new_mcts=1.0000 | failed=none") in output
    if three_turn:
        horizon = "turn-reply" if completed_plans else "three-turn"
        assert f"MCTS {horizon} | attempted=4 | completed=3 | selected=2 | verified=1" in output
        assert "MCTS adaptive rollouts | repeats=3->6 | extended=1" in output
        assert "verified=0->1 | rescued=1 | dropped=0 | reversed=0" in output
        assert "MCTS preference confidence | mean=0.2500" in output
        assert report["verified_turn_reply"]["max_next_turn_actions"] == next_actions


@pytest.mark.parametrize(("evaluate_saved", "screen_only", "blocks", "positive_screen"), [
    (False, False, 0, False), (True, False, 0, False), (False, True, 0, False), (False, True, 10, False),
    (False, False, 10, True),
])
def test_native_policy_cli_reports_proposal_and_keeps_replay_move_limit(
    tmp_path, monkeypatch, capsys, evaluate_saved, screen_only, blocks, positive_screen,
):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    import train_mcts_policy as script

    models = {name: torch.nn.Linear(2, 1) for name in ("incumbent.pt", "opponent.pt", "saved.pt")}
    saved_proposal = tmp_path / "saved.pt"
    monkeypatch.setattr(script, "load_model", lambda path, device: (models[path.name], None))
    monkeypatch.setattr(script.torch, "set_num_threads", lambda *_: None)
    monkeypatch.setattr(script, "value_replay_identity", lambda model, config, **kwargs: {"max_moves": config.max_moves})

    def run_round(model, frozen, training, mcts, settings, *, run_directory, replay_identity, **kwargs):
        assert model is models["incumbent.pt"] and frozen is models["opponent.pt"]
        assert settings.replay_only and settings.arena_max_moves == 2200
        assert settings.policy_fit_attempts == (1 if evaluate_saved or blocks else 2)
        assert settings.policy_fit_blocks == blocks
        if blocks:
            assert settings.policy_updates == 8
        assert settings.screen_only is screen_only
        assert settings.arena_on_positive_screen is positive_screen
        if positive_screen:
            assert (settings.arena_maps, settings.minimum_arena_maps) == (50, 45)
        assert settings.candidate_screen_finalists == (2 if screen_only else 3)
        assert settings.candidate_confirmation_maps == (8 if screen_only or positive_screen else 0)
        assert training.max_moves == replay_identity["max_moves"] == 1600
        assert "replay_only" not in replay_identity and "arena_max_moves" not in replay_identity
        assert not {
            "screen_only", "candidate_screen_finalists", "candidate_confirmation_maps", "policy_fit_blocks",
            "arena_on_positive_screen",
        } & replay_identity.keys()
        if evaluate_saved:
            proposal = kwargs["proposal"]
            assert proposal is models["saved.pt"] and not proposal.training
            assert all(not parameter.requires_grad for parameter in proposal.parameters())
        else:
            assert "proposal" not in kwargs
        return {
            "policy_accepted": False,
            "proposal_checkpoint": None if evaluate_saved else run_directory / "proposal.pt",
            "reason": "candidate_screen_complete" if screen_only else "gameplay_gain_not_confirmed",
        }

    monkeypatch.setattr(script, "run_mcts_policy_round", run_round)
    screen_args = ("--screen-only", "--candidate-screen-finalists", "2", "--candidate-confirmation-maps", "8")
    positive_args = (
        "--arena-on-positive-screen", "--candidate-confirmation-maps", "8", "--arena-maps", "50",
        "--minimum-arena-maps", "45",
    )
    block_args = ("--policy-fit-blocks", str(blocks), "--policy-updates", "8") if blocks else ()
    script.main([
        "--model-in", "incumbent.pt", "--opponent", "opponent.pt", "--device", "cpu",
        "--checkpoint-dir", str(tmp_path / "models"), "--replay-dir", str(tmp_path / "replay"),
        "--project", str(tmp_path), "--seed", "101", "--evaluation-seed", "201", "--three-turn",
        "--arena-max-moves", "2200",
        *(("--proposal-in", str(saved_proposal)) if evaluate_saved else ("--replay-only",)),
        *(screen_args if screen_only else ()),
        *(positive_args if positive_screen else ()),
        *block_args,
    ])

    run_directory = tmp_path / "mcts_policy" / "train"
    proposal = saved_proposal if evaluate_saved else run_directory / "round_001" / "proposal.pt"
    report = json.loads((run_directory / "summary.json").read_text(encoding="utf-8"))
    assert report["proposal_checkpoint"] == report["rounds"][0]["proposal_checkpoint"] == str(proposal)
    assert not report["rounds"][0]["policy_accepted"]
    assert report["incumbent"] == "incumbent.pt"
    if screen_only:
        assert report["rounds"][0]["reason"] == "candidate_screen_complete"
    assert f"checkpoint={proposal}" in capsys.readouterr().out


@pytest.mark.parametrize("existing", ["incumbent.pt", "opponent.pt"])
def test_native_policy_cli_rejects_proposal_aliasing_an_input_checkpoint(tmp_path, monkeypatch, capsys, existing):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    import train_mcts_policy as script

    with pytest.raises(SystemExit) as error:
        script._arguments([
            "--model-in", str(tmp_path / "incumbent.pt"), "--opponent", str(tmp_path / "opponent.pt"),
            "--checkpoint-dir", str(tmp_path / "models"), "--replay-dir", str(tmp_path / "replay"),
            "--evaluation-seed", "201", "--proposal-in", str(tmp_path / "same" / ".." / existing),
        ])
    assert error.value.code == 2
    assert "--proposal-in must identify a separate checkpoint" in capsys.readouterr().err


def test_native_policy_cli_rejects_screen_only_with_saved_proposal(monkeypatch, capsys):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    import train_mcts_policy as script

    with pytest.raises(SystemExit) as error:
        script._arguments([
            "--model-in", "incumbent.pt", "--opponent", "opponent.pt",
            "--checkpoint-dir", "models", "--replay-dir", "replay",
            "--evaluation-seed", "201", "--screen-only", "--proposal-in", "saved.pt",
        ])
    assert error.value.code == 2
    assert "--screen-only and --proposal-in are mutually exclusive" in capsys.readouterr().err


@pytest.mark.parametrize("conflict", [("--screen-only",), ("--proposal-in", "saved.pt")])
def test_native_policy_cli_rejects_incompatible_positive_screen_arena_options(monkeypatch, capsys, conflict):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    import train_mcts_policy as script

    with pytest.raises(SystemExit) as error:
        script._arguments([
            "--model-in", "incumbent.pt", "--opponent", "opponent.pt",
            "--checkpoint-dir", "models", "--replay-dir", "replay",
            "--evaluation-seed", "201", "--arena-on-positive-screen", *conflict,
        ])
    assert error.value.code == 2
    assert "--arena-on-positive-screen is mutually exclusive" in capsys.readouterr().err


def test_native_policy_cli_requires_confirmation_for_positive_screen_arena(monkeypatch, capsys):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    import train_mcts_policy as script

    with pytest.raises(SystemExit) as error:
        script.main([
            "--model-in", "incumbent.pt", "--opponent", "opponent.pt",
            "--checkpoint-dir", "models", "--replay-dir", "replay",
            "--evaluation-seed", "201", "--three-turn", "--arena-on-positive-screen",
        ])
    assert error.value.code == 2
    assert "requires candidate confirmation" in capsys.readouterr().err


@pytest.mark.parametrize(("flags", "message"), [
    (("--three-turn", "--policy-fit-blocks", "1"), "requires --three-turn and at least two blocks"),
    (("--policy-fit-blocks", "10"), "requires --three-turn and at least two blocks"),
    (("--three-turn", "--policy-fit-blocks", "10", "--policy-fit-attempts", "2"), "is mutually exclusive"),
    (("--three-turn", "--policy-fit-blocks", "10", "--proposal-in", "saved.pt"), "is mutually exclusive"),
])
def test_native_policy_cli_rejects_incompatible_block_options(monkeypatch, capsys, flags, message):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    import train_mcts_policy as script

    with pytest.raises(SystemExit) as error:
        script._arguments([
            "--model-in", "incumbent.pt", "--opponent", "opponent.pt",
            "--checkpoint-dir", "models", "--replay-dir", "replay",
            "--evaluation-seed", "201", *flags,
        ])
    assert error.value.code == 2
    assert f"--policy-fit-blocks {message}" in capsys.readouterr().err


@pytest.mark.parametrize(("flags", "message"), [
    (("--three-turn", "--rollout-max-repeats", "2"), "--rollout-max-repeats must be at least --rollout-repeats"),
    (("--rollout-max-repeats", "6"), "--rollout-max-repeats above --rollout-repeats requires --three-turn"),
    (("--three-turn", "--rollout-tie-extension-fraction", "nan"), "--rollout-tie-extension-fraction must be finite"),
    (("--three-turn", "--rollout-tie-extension-fraction", "1.1"), "--rollout-tie-extension-fraction must be finite"),
])
def test_native_policy_cli_rejects_invalid_adaptive_rollout_options(monkeypatch, capsys, flags, message):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    import train_mcts_policy as script

    with pytest.raises(SystemExit) as error:
        script._arguments([
            "--model-in", "incumbent.pt", "--opponent", "opponent.pt",
            "--checkpoint-dir", "models", "--replay-dir", "replay",
            "--evaluation-seed", "201", *flags,
        ])
    assert error.value.code == 2
    assert message in capsys.readouterr().err
