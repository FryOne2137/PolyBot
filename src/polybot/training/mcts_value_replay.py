"""Persist terminal value labels by whole map and collect new paired games."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, replace
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Callable, Iterable, Mapping, Sequence
from zipfile import BadZipFile

import numpy as np
import torch

from ..config import MCTSConfig, TrainingConfig
from ..models.policy_value_belief import PolicyValueBeliefNet
from ..planning.turn_reply import TurnReplyConfig
from .flat_experiments import model_fingerprint
from .flat_value import EncodedValuePosition, VALUE_PHASES
from .mcts_value import collect_mcts_terminal_value_games
from .routed_self_play_pool import _EVALUATION_POSITION_RECOVERY_CYCLES


_SCHEMA = 1
_MAX_MAP_SEED = 2**31 - 1


def value_replay_identity(
    model: PolicyValueBeliefNet,
    training: TrainingConfig,
    *,
    visible_action_history: int,
    split: str = "train",
) -> dict[str, Any]:
    """The observations and encoded features stay valid across value-head updates."""
    if split not in {"train", "selection"}:
        raise ValueError("value replay split must be 'train' or 'selection'")
    from PolyEnv import SelfPlayPool

    architecture = asdict(model.config)
    digest = sha256(json.dumps(architecture, sort_keys=True).encode())
    for name, tensor in sorted(model.state_dict().items()):
        if name.startswith(("value_head.", "shared_action_policy.", "belief_")):
            continue
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str((value.shape, value.dtype)).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return {
        "encoder_fingerprint": digest.hexdigest(),
        "feature_width": int(model.config.d_model),
        "map_size": int(training.map_size),
        "map_type": training.map_type,
        "player_tribes": list(training.player_tribes),
        "max_moves": int(training.max_moves),
        "visible_action_history": int(visible_action_history),
        "split": split,
        "feature_source": "routed_public_before_move",
        "actor_search_native_api": hasattr(SelfPlayPool, "submit_actor_beliefs"),
        "phase_definition": "thirds_of_completed_game_by_action_index",
    }


def _map_seeds(values: Iterable[int]) -> set[int]:
    seeds = set()
    for value in values:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise ValueError("value replay seeds must be integers")
        seed = int(value)
        if not 1 <= seed <= _MAX_MAP_SEED:
            raise ValueError("value replay seeds must be positive 31-bit integers")
        seeds.add(seed)
    return seeds


def _read_replay_seed_metadata(metadata: Mapping[str, Any]) -> tuple[set[int], set[int]]:
    if not isinstance(metadata, Mapping) or metadata.get("schema") != _SCHEMA:
        raise ValueError("unsupported terminal value replay schema")
    attempted = _map_seeds(metadata["attempted_map_seeds"])
    evaluations = _map_seeds(metadata["evaluation_map_seeds"])
    if attempted & evaluations:
        raise ValueError("terminal value replay overlaps its historical evaluation maps")
    return attempted, evaluations


def read_value_replay_seed_history(path: Path) -> tuple[set[int], set[int]]:
    """Reserve historically used maps across runs without loading feature arrays."""
    path = Path(path)
    if not path.exists():
        return set(), set()
    try:
        with np.load(path, allow_pickle=False) as archive:
            return _read_replay_seed_metadata(json.loads(str(archive["metadata"].item())))
    except (BadZipFile, EOFError, KeyError, OSError, TypeError) as error:
        raise ValueError(f"cannot read terminal value replay history {path}") from error


def collect_value_replay_games(
    model: PolicyValueBeliefNet,
    opponent: PolicyValueBeliefNet,
    training: TrainingConfig,
    mcts: MCTSConfig,
    games: int,
    *,
    source: str,
    leaf_value_scale: float,
    opponent_value_scale: float,
    excluded_map_seeds: Iterable[int],
    positions_per_game: int,
    num_envs: int,
    num_threads: int | None,
    visible_action_history: int,
    max_pending_leaves: int,
    label: str,
    belief_retries: int = 4,
    position_callback: Callable[[EncodedValuePosition, Any, Sequence[int]], None] | None = None,
    replace_incomplete: bool = True,
    turn_reply: TurnReplyConfig | None = None,
    turn_reply_value_scale: float = 1.0,
    belief_recovery_cycles: int = _EVALUATION_POSITION_RECOVERY_CYCLES,
    prior_scale: float = 0.0,
    belief_action_mode: str = "root_shield",
    turn_starts_only: bool = False,
) -> tuple[list[EncodedValuePosition], dict[str, Any]]:
    """Collect only terminal label pairs, including valid pairs from partial batches."""
    if source not in {"raw", "mcts"}:
        raise ValueError("terminal value collection source must be 'raw' or 'mcts'")
    if games < 2 or games % 2 or num_envs < 2 or positions_per_game < len(VALUE_PHASES):
        raise ValueError("terminal value collection needs paired games and positions across three phases")
    if not (0 <= leaf_value_scale <= 1 and 0 <= opponent_value_scale <= 1):
        raise ValueError("terminal value scales must be between zero and one")
    excluded = _map_seeds(excluded_map_seeds)
    actual_scale = float(leaf_value_scale) if source == "mcts" else 0.0
    sampling_options = {"turn_starts_only": True} if turn_starts_only else {}
    search_options = {}
    reply_metadata = {}
    if source == "mcts":
        search_options.update(
            belief_recovery_cycles=belief_recovery_cycles, prior_scale=prior_scale,
            belief_action_mode=belief_action_mode,
        )
        if turn_reply is not None:
            if not 0 <= turn_reply_value_scale <= 1:
                raise ValueError("turn-reply value scale must be between zero and one")
            search_options.update(
                turn_reply=turn_reply, turn_reply_value_scale=turn_reply_value_scale,
            )
            sampling_options["turn_starts_only"] = True
            reply_metadata.update(
                turn_reply=asdict(turn_reply), turn_reply_value_scale=turn_reply_value_scale,
                prior_scale=prior_scale, belief_recovery_cycles=belief_recovery_cycles,
                belief_action_mode=belief_action_mode,
            )
    candidate_fingerprint = model_fingerprint(model)
    opponent_fingerprint = model_fingerprint(opponent)
    rows, report = collect_mcts_terminal_value_games(
        model, opponent, training, mcts, games, positions_per_game=positions_per_game,
        excluded_map_seeds=sorted(excluded), num_envs=num_envs, num_threads=num_threads,
        visible_action_history=visible_action_history, max_pending_leaves=max_pending_leaves,
        opponent_value_scale=opponent_value_scale, leaf_value_scale=actual_scale,
        label=label, model_a_uses_mcts=(source == "mcts"), belief_retries=belief_retries,
        position_callback=position_callback,
        replace_incomplete=replace_incomplete,
        include_forced_value_positions=True,
        **sampling_options, **search_options,
    )
    attempted = _map_seeds(report["attempted_map_seeds"])
    if attempted & excluded or not {int(row.game_key[0]) for row in rows} <= attempted:
        raise RuntimeError("terminal value collector returned incompatible map provenance")
    seats: dict[int, set[int]] = {}
    for row in rows:
        seed, side = row.game_key
        seats.setdefault(seed, set()).add(side)
    labelled_maps = {seed for seed, sides in seats.items() if sides == {0, 1}}
    if len(labelled_maps) != len(seats):
        rows = [row for row in rows if row.game_key[0] in labelled_maps]
    return rows, {
        **report,
        "labelled_maps": len(labelled_maps),
        "unlabelled_terminal_maps": len(set(report.get("map_seeds", ())) - labelled_maps),
        "positions": len(rows),
        "stage_label": label,
        "source": source,
        "candidate_fingerprint": candidate_fingerprint,
        "opponent_fingerprint": opponent_fingerprint,
        "leaf_value_scale": actual_scale,
        "opponent_leaf_value_scale": float(opponent_value_scale) if source == "mcts" else None,
        "mcts": asdict(mcts) if source == "mcts" else None,
        **reply_metadata,
    }


class ValueReplay:
    """A bounded replay of paired terminal games; map attempts survive eviction."""

    def __init__(
        self,
        path: Path,
        *,
        identity: Mapping[str, Any],
        capacity: int,
        reserved_map_seeds: Iterable[int] = (),
    ) -> None:
        if capacity < 2:
            raise ValueError("terminal value replay needs capacity for both seats of a map")
        self.path = Path(path)
        self.identity = json.loads(json.dumps(identity, sort_keys=True, allow_nan=False))
        self.capacity = int(capacity)
        self.feature_width = int(self.identity["feature_width"])
        if self.feature_width < 1:
            raise ValueError("value replay needs a positive feature width")
        self._reserved = _map_seeds(reserved_map_seeds)
        self._maps: dict[int, list[EncodedValuePosition]] = {}
        self._attempted: set[int] = set()
        self._evaluation_maps: set[int] = set()
        self._sources: list[dict[str, Any]] = []
        self._loaded = not self.path.exists()
        self._generation: tuple[int, int, int] | None = None

    @property
    def attempted_map_seeds(self) -> set[int]:
        return self._attempted.copy()

    @property
    def map_seeds(self) -> set[int]:
        return set(self._maps)

    @property
    def evaluation_map_seeds(self) -> set[int]:
        return self._evaluation_maps.copy()

    def reserve_evaluation_maps(self, seeds: Iterable[int]) -> None:
        """Record held-out seeds permanently before entering the arena."""
        if not self._loaded:
            raise RuntimeError("load the existing value replay before reserving maps")
        seeds = _map_seeds(seeds)
        if overlap := seeds & self._attempted:
            raise ValueError(f"terminal value replay overlaps reserved maps: {sorted(overlap)[:8]}")
        self._evaluation_maps.update(seeds)

    def _checked_batches(
        self, examples: Sequence[EncodedValuePosition],
    ) -> dict[int, list[EncodedValuePosition]]:
        batches: dict[int, list[EncodedValuePosition]] = {}
        game_targets: dict[tuple[int, int], float] = {}
        for row in examples:
            if not isinstance(row, EncodedValuePosition) or len(row.game_key) != 2:
                raise ValueError("value replay requires terminal positions keyed by map and seat")
            (seed,) = _map_seeds([row.game_key[0]])
            seat = row.game_key[1]
            if isinstance(seat, (bool, np.bool_)) or not isinstance(seat, (int, np.integer)) or seat not in (0, 1):
                raise ValueError("value replay positions must identify one of the two seats")
            target = float(row.return_target)
            if (target not in (-1.0, 0.0, 1.0) or row.to_root_sign != 1 or row.supervision_weight != 1.0
                    or row.gap_weight != 1.0 or row.phase not in VALUE_PHASES
                    or not isinstance(row.turn, (int, np.integer)) or not 0 <= row.turn <= _MAX_MAP_SEED):
                raise ValueError("value replay accepts unweighted terminal labels with a game phase")
            features = np.array(row.features, dtype=np.float32, copy=True)
            if features.shape != (self.feature_width,) or not np.isfinite(features).all():
                raise ValueError("value replay features are nonfinite or do not match the stored encoder")
            features.setflags(write=False)
            key = (seed, int(seat))
            if game_targets.setdefault(key, target) != target:
                raise ValueError("value replay has conflicting outcomes for one game")
            batches.setdefault(seed, []).append(replace(row, game_key=key, features=features))
        for seed in batches:
            if (seed, 0) not in game_targets or (seed, 1) not in game_targets:
                raise ValueError("value replay requires both seats of a completed map")
        return batches

    def _resize(self, maps: dict[int, list[EncodedValuePosition]]) -> None:
        count = sum(map(len, maps.values()))
        while len(maps) > 1 and count > self.capacity:
            count -= len(maps.pop(next(iter(maps))))
        if count > self.capacity:
            # Keep both seats and sample the available phases without assuming
            # an equal number of actions in opening, midgame, and late game.
            seed, rows = next(iter(maps.items()))
            groups = [[row for row in rows if row.phase == phase and row.game_key[1] == seat]
                      for phase in VALUE_PHASES for seat in (0, 1)]
            chosen = [next(row for row in rows if row.game_key[1] == seat) for seat in (0, 1)]
            chosen_ids = {id(row) for row in chosen}
            for index in range(max(map(len, groups))):
                for group in groups:
                    if len(chosen) == self.capacity:
                        break
                    if index < len(group) and id(group[index]) not in chosen_ids:
                        chosen.append(group[index])
                if len(chosen) == self.capacity:
                    break
            maps[seed] = chosen

    def _check_reserved(self, attempted: set[int]) -> None:
        overlap = attempted & (self._reserved | self._evaluation_maps)
        if overlap:
            raise ValueError(f"terminal value replay overlaps reserved maps: {sorted(overlap)[:8]}")

    def extend(
        self,
        examples: Sequence[EncodedValuePosition],
        *,
        collection: Mapping[str, Any] | None = None,
    ) -> int:
        """Admit an identified collection once, including attempts with no labels."""
        if not self._loaded:
            raise RuntimeError("load the existing value replay before extending it")
        batches = self._checked_batches(examples)
        attempted = _map_seeds(collection["attempted_map_seeds"]) if collection is not None else set(batches)
        if not batches.keys() <= attempted:
            raise ValueError("terminal value positions lack recorded map attempts")
        self._check_reserved(attempted)
        if overlap := attempted & self._attempted:
            raise ValueError(f"terminal value replay has already attempted maps: {sorted(overlap)[:8]}")
        source = None
        if collection is not None and attempted:
            source = {key: collection[key] for key in (
                "stage_label", "source", "candidate_fingerprint", "opponent_fingerprint",
                "leaf_value_scale", "opponent_leaf_value_scale", "mcts", "terminal_games",
                "sampling", "turn_reply", "turn_reply_value_scale", "prior_scale",
                "belief_recovery_cycles", "belief_action_mode",
            ) if key in collection}
            source.update(attempted_map_seeds=sorted(attempted), labelled_map_seeds=sorted(batches),
                          positions=len(examples))
            source = json.loads(json.dumps(source, allow_nan=False))
        self._maps.update(batches)
        self._resize(self._maps)
        self._attempted.update(attempted)
        if source is not None:
            self._sources.append(source)
        return sum(len(rows) for seed, rows in self._maps.items() if seed in batches)

    def snapshot(self) -> list[EncodedValuePosition]:
        return [row for rows in self._maps.values() for row in rows]

    def summary(self) -> dict[str, Any]:
        rows = self.snapshot()
        phases = Counter(row.phase for row in rows)
        return {
            "path": str(self.path),
            "capacity": self.capacity,
            "positions": len(rows),
            "maps": len(self._maps),
            "map_seeds": sorted(self._maps),
            "attempted_map_seeds": sorted(self._attempted),
            "evaluation_map_seeds": sorted(self._evaluation_maps),
            "source_collections": len(self._sources),
            "phases": {phase: phases[phase] for phase in VALUE_PHASES},
        }

    def _file_generation(self) -> tuple[int, int, int] | None:
        try:
            stat = self.path.stat()
        except FileNotFoundError:
            return None
        return stat.st_ino, stat.st_mtime_ns, stat.st_size

    def load(self) -> dict[str, Any]:
        """Restore a matching archive, preserving the original on validation errors."""
        generation = self._file_generation()
        if generation is None:
            self._loaded = True
            return self.summary()
        try:
            with np.load(self.path, allow_pickle=False) as archive:
                metadata = json.loads(str(archive["metadata"].item()))
                if not isinstance(metadata, Mapping) or metadata.get("identity") != self.identity:
                    raise ValueError("terminal value replay identity or schema differs from this run")
                attempted, evaluation_maps = _read_replay_seed_metadata(metadata)
                self._check_reserved(attempted)
                sources = metadata["sources"]
                if not isinstance(sources, list) or not all(isinstance(item, dict) for item in sources):
                    raise ValueError("terminal value replay collection metadata is malformed")
                features = archive["features"]
                fields = [archive[name] for name in ("turns", "targets", "seeds", "seats", "phases")]
                if (features.ndim != 2 or features.shape[1] != self.feature_width
                        or any(field.shape != (len(features),) for field in fields)):
                    raise ValueError("terminal value replay columns differ from the encoded row layout")
                turns, targets, seeds, seats, phases = fields
                if (not all(np.issubdtype(array.dtype, np.integer) for array in (turns, seeds, seats, phases))
                        or np.any((phases < 0) | (phases >= len(VALUE_PHASES)))):
                    raise ValueError("terminal value replay positions have invalid map or phase metadata")
                examples = [
                    EncodedValuePosition(feature, int(turn), float(target), (int(seed), int(seat)),
                                         VALUE_PHASES[int(phase)])
                    for feature, turn, target, seed, seat, phase in zip(
                        features, turns, targets, seeds, seats, phases, strict=True
                    )
                ]
                maps = self._checked_batches(examples)
                if not maps.keys() <= attempted:
                    raise ValueError("terminal value replay contains positions without an attempted map")
        except (BadZipFile, EOFError, KeyError, OSError, TypeError) as error:
            raise ValueError(f"cannot read terminal value replay {self.path}") from error
        if self._file_generation() != generation:
            raise RuntimeError("terminal value replay changed while it was loading")
        self._resize(maps)
        self._maps, self._attempted, self._sources = maps, attempted, sources
        self._evaluation_maps = evaluation_maps
        self._generation, self._loaded = generation, True
        return self.summary()

    def save(self) -> None:
        """Flush a complete archive beside the destination, then replace it atomically."""
        if not self._loaded:
            raise RuntimeError("load the existing value replay before saving it")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        metadata = {
            "schema": _SCHEMA, "identity": self.identity,
            "attempted_map_seeds": sorted(self._attempted),
            "evaluation_map_seeds": sorted(self._evaluation_maps),
            "sources": self._sources,
        }
        rows = self.snapshot()
        descriptor, filename = tempfile.mkstemp(dir=self.path.parent, prefix=self.path.name, suffix=".tmp")
        try:
            with os.fdopen(descriptor, "wb") as stream:
                np.savez_compressed(
                    stream, metadata=np.asarray(json.dumps(metadata, allow_nan=False, sort_keys=True)),
                    features=(np.stack([row.features for row in rows]) if rows else
                              np.empty((0, self.feature_width), dtype=np.float32)),
                    turns=np.asarray([row.turn for row in rows], dtype=np.int32),
                    targets=np.asarray([row.return_target for row in rows], dtype=np.float32),
                    seeds=np.asarray([row.game_key[0] for row in rows], dtype=np.int64),
                    seats=np.asarray([row.game_key[1] for row in rows], dtype=np.int8),
                    phases=np.asarray([VALUE_PHASES.index(row.phase) for row in rows], dtype=np.int8),
                )
                stream.flush()
                os.fsync(stream.fileno())
            if self._file_generation() != self._generation:
                raise RuntimeError("terminal value replay changed on disk; reload before saving")
            stat = Path(filename).stat()
            os.replace(filename, self.path)
            self._generation = stat.st_ino, stat.st_mtime_ns, stat.st_size
        finally:
            Path(filename).unlink(missing_ok=True)
