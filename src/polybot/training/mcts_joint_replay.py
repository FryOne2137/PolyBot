"""Persist value and belief examples from collection games beside policy replay."""

from contextlib import closing
from dataclasses import fields
from io import BytesIO
import sqlite3

import numpy as np

from .replay_buffer import TrainingExample


_EXAMPLE_FIELDS = tuple(field.name for field in fields(TrainingExample) if field.name != "map_seed")


def _encode(example: TrainingExample) -> bytes:
    # Optional fields omitted here recover their TrainingExample defaults on
    # read. Preserve array shapes and dtypes, including empty action history.
    values = {name: value for name in _EXAMPLE_FIELDS if (value := getattr(example, name)) is not None}
    with BytesIO() as data:
        np.savez_compressed(data, **values)
        return data.getvalue()


def _decode(seed: int, payload: bytes) -> TrainingExample:
    values = {}
    with np.load(BytesIO(payload), allow_pickle=False) as data:
        for name in data.files:
            array = data[name]
            values[name] = array.item() if array.ndim == 0 else array
    # Use the ledger's map identifier, not metadata supplied by the payload.
    values["map_seed"] = seed
    return TrainingExample(**values)


def joint_aux_replay(path, identity, examples, training_maps, capacity=4096) -> list[TrainingExample]:
    """Append training-only labels and return the bounded cache for this identity."""
    if capacity < 1:
        raise ValueError("the joint auxiliary replay capacity must be positive")
    current_maps = set(training_maps)
    payloads = []
    for example in examples:
        if example.map_seed is None or example.map_seed not in current_maps:
            raise ValueError("joint auxiliary target does not belong to this round's collection maps")
        payloads.append((identity, _encode(example), int(example.map_seed)))

    with closing(sqlite3.connect(path, timeout=30)) as database, database:
        database.execute("BEGIN IMMEDIATE")
        database.execute("""
            CREATE TABLE IF NOT EXISTS mcts_joint_targets (
                id INTEGER PRIMARY KEY, identity TEXT NOT NULL, map_seed INTEGER NOT NULL, payload BLOB NOT NULL
            )
        """)
        database.execute("CREATE INDEX IF NOT EXISTS mcts_joint_identity ON mcts_joint_targets(identity, id)")
        saved = database.executemany("""
            INSERT INTO mcts_joint_targets (identity, map_seed, payload)
            SELECT ?, seed, ? FROM maps WHERE seed = ? AND split = 'mcts_policy_train'
        """, payloads)
        if saved.rowcount != len(payloads):
            raise ValueError("joint auxiliary target map is not reserved for training")
        database.execute("""
            DELETE FROM mcts_joint_targets WHERE identity = ? AND id NOT IN (
                SELECT targets.id FROM mcts_joint_targets AS targets JOIN maps ON targets.map_seed = maps.seed
                WHERE targets.identity = ? AND maps.split = 'mcts_policy_train'
                ORDER BY targets.id DESC LIMIT ?
            )
        """, (identity, identity, capacity))
        rows = database.execute("""
            SELECT targets.map_seed, targets.payload FROM mcts_joint_targets AS targets
            JOIN maps ON targets.map_seed = maps.seed
            WHERE targets.identity = ? AND maps.split = 'mcts_policy_train'
            ORDER BY targets.id
        """, (identity,))
        return [_decode(seed, payload) for seed, payload in rows]
