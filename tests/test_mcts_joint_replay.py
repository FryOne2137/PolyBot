from contextlib import closing
from dataclasses import fields
import sqlite3

import numpy as np
import pytest

from polybot.training.mcts_joint_replay import joint_aux_replay
from polybot.training.replay_buffer import TrainingExample


@pytest.fixture
def ledger(tmp_path):
    database_path = tmp_path / "maps.sqlite"
    with closing(sqlite3.connect(database_path)) as database, database:
        database.execute("CREATE TABLE maps (seed INTEGER PRIMARY KEY, split TEXT NOT NULL)")
        database.executemany("INSERT INTO maps VALUES (?, ?)", [
            (11, "mcts_policy_train"), (12, "mcts_policy_train"), (13, "mcts_policy_arena"),
            (14, "mcts_policy_train"),
        ])
    return database_path


def _example(seed, *, value=-1.0, complete=True, history=True):
    return TrainingExample(
        map_tokens=np.array([[1, 0], [0, -1]], dtype=np.int16),
        global_features=np.array([0.75, 0.125], dtype=np.float32),
        event_features=np.array([0.5], dtype=np.float32),
        action_categorical=np.array([[1, 0], [8, 1]], dtype=np.int64),
        action_continuous=np.array([[0.5], [0.25]], dtype=np.float32),
        policy_target=np.zeros(2, dtype=np.float32),
        full_map_target=np.array([[1, 0], [1, 5]], dtype=np.int32),
        hidden_mask=np.array([False, True]),
        player_id=1,
        map_seed=seed,
        action_history=np.arange(24, dtype=np.float32).reshape(2, 12) if history else None,
        action_history_mask=np.array([False, True]) if history else None,
        value_target=value,
        policy_loss_weight=0.0,
        value_loss_weight=float(complete),
        bridge_priority=True,
        engine_action_constraint_tiles=np.array([False, True]),
        engine_action_constraint_score=1.5,
    )


def test_joint_replay_round_trips_public_inputs_and_separate_labels(ledger):
    terminal = _example(11)
    truncated = _example(12, value=0.0, complete=False, history=False)

    joint_aux_replay(ledger, "first", [terminal], training_maps=[11])
    loaded = joint_aux_replay(ledger, "first", [truncated], training_maps=[12])
    assert len(loaded) == 2
    for saved, restored in zip((terminal, truncated), loaded, strict=True):
        for field in fields(TrainingExample):
            expected, actual = getattr(saved, field.name), getattr(restored, field.name)
            if isinstance(expected, np.ndarray):
                np.testing.assert_array_equal(actual, expected)
                assert actual.dtype == expected.dtype
            else:
                assert actual == expected


def test_joint_replay_bounds_each_identity_and_keeps_only_training_maps(ledger):
    joint_aux_replay(ledger, "first", [_example(11)], training_maps=[11])
    joint_aux_replay(ledger, "second", [_example(12)], training_maps=[12])
    loaded = joint_aux_replay(ledger, "first", [_example(12), _example(14)], training_maps=[12, 14], capacity=2)
    assert [row.map_seed for row in loaded] == [12, 14]
    with closing(sqlite3.connect(ledger)) as database, database:
        database.execute("UPDATE maps SET split='mcts_policy_arena' WHERE seed=12")
    assert [row.map_seed for row in joint_aux_replay(ledger, "first", [], training_maps=[])] == [14]
    assert joint_aux_replay(ledger, "second", [], training_maps=[]) == []


def test_joint_replay_rejects_mixed_map_append_atomically(ledger):
    with pytest.raises(ValueError, match="collection maps"):
        joint_aux_replay(ledger, "first", [_example(12)], training_maps=[11])
    with pytest.raises(ValueError, match="reserved for training"):
        joint_aux_replay(ledger, "first", [_example(11), _example(13)], training_maps=[11, 13])
    assert joint_aux_replay(ledger, "first", [], training_maps=[]) == []
