import numpy as np
import pytest
import torch

from polybot.config import MCTSConfig, ModelConfig, TrainingConfig
from polybot.models.policy_value_belief import PolicyValueBeliefNet
from polybot.planning.turn_reply import TurnReplyConfig
from polybot.training import mcts_value_replay as replay_module
from polybot.training.flat_value import EncodedValuePosition
from polybot.training.mcts_value_replay import ValueReplay, collect_value_replay_games, value_replay_identity


def terminal_map(seed):
    return [EncodedValuePosition(np.full(4, seed + seat, np.float32), 3 + seat,
        1.0 if seat == 0 else -1.0, (seed, seat), "opening" if seat == 0 else "late")
        for seat in (0, 1)]


def test_replay_preserves_map_role_for_evicted_maps_and_failed_attempts(tmp_path):
    path = tmp_path / "value.npz"
    identity = {"feature_width": 4, "split": "train"}
    replay = ValueReplay(path, identity=identity, capacity=2, reserved_map_seeds=[90])
    replay.reserve_evaluation_maps([91, 92])
    replay.extend(terminal_map(10), collection={"source": "raw", "attempted_map_seeds": [10, 11]})
    replay.extend(terminal_map(20), collection={"source": "mcts", "attempted_map_seeds": [20]})
    replay.save()

    restored = ValueReplay(path, identity=identity, capacity=2, reserved_map_seeds=[90])
    summary = restored.load()
    assert summary["phases"] == {"opening": 1, "mid": 0, "late": 1}
    assert restored.map_seeds == {20}
    assert restored.attempted_map_seeds == {10, 11, 20}
    assert restored.evaluation_map_seeds == {91, 92}
    assert replay_module.read_value_replay_seed_history(path) == ({10, 11, 20}, {91, 92})
    assert replay_module.read_value_replay_seed_history(tmp_path / "missing.npz") == (set(), set())
    assert len(restored.snapshot()) == 2
    np.testing.assert_array_equal(restored.snapshot()[1].features, [21] * 4)
    restored.reserve_evaluation_maps([92])
    with pytest.raises(ValueError, match="already attempted"):
        restored.extend(terminal_map(10))
    with pytest.raises(ValueError, match="overlaps reserved"):
        restored.extend(terminal_map(91))
    with pytest.raises(ValueError, match="overlaps reserved"):
        restored.reserve_evaluation_maps([11])
    with pytest.raises(ValueError, match="overlaps reserved"):
        ValueReplay(path, identity=identity, capacity=2, reserved_map_seeds=[10]).load()
    with pytest.raises(ValueError, match="identity"):
        ValueReplay(path, identity={**identity, "split": "selection"}, capacity=2).load()


def test_replay_rejects_bad_games_without_mutating_previous_rows(tmp_path):
    replay = ValueReplay(tmp_path / "value.npz", identity={"feature_width": 4}, capacity=3)
    replay.extend(terminal_map(5))
    source = terminal_map(10)
    with pytest.raises(ValueError, match="both seats"):
        replay.extend(source[:1])
    bad_frame = EncodedValuePosition(np.ones(4, dtype=np.float32), 0, 0.3, (10, 0), "opening")
    with pytest.raises(ValueError, match="terminal labels"):
        replay.extend([bad_frame, source[1]])
    assert replay.attempted_map_seeds == {5}
    assert {row.game_key for row in replay.snapshot()} == {(5, 0), (5, 1)}


def test_replay_save_keeps_existing_archive_across_interrupted_write(tmp_path, monkeypatch):
    path = tmp_path / "value.npz"
    identity = {"feature_width": 4}
    replay = ValueReplay(path, identity=identity, capacity=10)
    replay.extend(terminal_map(7))
    replay.save()
    retained = path.read_bytes()
    replay.extend(terminal_map(8))

    def interrupted(*args):
        raise OSError("save interrupted")

    monkeypatch.setattr(replay_module.os, "replace", interrupted)
    with pytest.raises(OSError, match="interrupted"):
        replay.save()
    assert path.read_bytes() == retained
    assert list(tmp_path.iterdir()) == [path]


def test_encoder_identity_survives_value_only_fit_but_rejects_encoder_change():
    model = PolicyValueBeliefNet(ModelConfig(d_model=32, attention_heads=4, transformer_layers=1))
    config = TrainingConfig(device="cpu")
    identity = value_replay_identity(model, config, visible_action_history=32)
    with torch.no_grad():
        next(model.value_head.parameters()).add_(1)
    assert value_replay_identity(model, config, visible_action_history=32) == identity
    with torch.no_grad():
        next(model.action_encoder.position_readout.parameters()).add_(1)
    assert value_replay_identity(model, config, visible_action_history=32) != identity


@pytest.mark.parametrize(("source", "turn_starts_only"), [("raw", False), ("raw", True), ("mcts", False)])
def test_collection_routes_source_and_passes_through_completed_positions(monkeypatch, source, turn_starts_only):
    model = PolicyValueBeliefNet(ModelConfig(d_model=32, attention_heads=4, transformer_layers=1))
    rows = terminal_map(10)
    observed = []
    turn_reply = TurnReplyConfig(third_turn_max_actions=12)

    def collect(model, opponent, training, mcts, games, **kwargs):
        assert games == 4
        assert kwargs["model_a_uses_mcts"] is (source == "mcts")
        assert kwargs["leaf_value_scale"] == (0.25 if source == "mcts" else 0.0)
        assert kwargs["excluded_map_seeds"] == [7, 9]
        assert kwargs["replace_incomplete"] is False
        if source == "mcts":
            assert kwargs["turn_reply"] is turn_reply
            assert kwargs["turn_reply_value_scale"] == 0.0
            assert kwargs["turn_starts_only"]
            assert kwargs["prior_scale"] == 1.0 and kwargs["belief_recovery_cycles"] == 3
        else:
            assert not {"turn_reply", "prior_scale", "belief_recovery_cycles"} & kwargs.keys()
            assert kwargs.get("turn_starts_only", False) is turn_starts_only
        kwargs["position_callback"](rows[0], "position", [1, 2])
        return rows, {"valid": False, "attempted_map_seeds": [10, 11], "terminal_games": 2}

    monkeypatch.setattr(replay_module, "collect_mcts_terminal_value_games", collect)
    result, report = collect_value_replay_games(
        model, model, TrainingConfig(device="cpu", seed=9), MCTSConfig(), 4,
        source=source, leaf_value_scale=0.25, opponent_value_scale=1.0, excluded_map_seeds={7, 9},
        positions_per_game=6, num_envs=2, num_threads=1, visible_action_history=32,
        max_pending_leaves=4, label="terminal training", position_callback=lambda *args: observed.append(args),
        replace_incomplete=False, turn_reply=turn_reply, turn_reply_value_scale=0.0,
        prior_scale=1.0, belief_recovery_cycles=3, turn_starts_only=turn_starts_only,
    )

    assert result is rows and report["terminal_games"] == 2
    assert report["source"] == source and len(report["candidate_fingerprint"]) == 64
    if source == "mcts":
        assert report["turn_reply"]["third_turn_max_actions"] == 12
        assert report["turn_reply_value_scale"] == 0.0
    else:
        assert "turn_reply" not in report
    assert observed == [(rows[0], "position", [1, 2])]
