"""Label, persist and fit paired value examples from full-turn search."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from copy import deepcopy
from dataclasses import dataclass
from itertools import islice
import json
import os
from pathlib import Path
import tempfile
from typing import TYPE_CHECKING

import numpy as np
import torch
from tqdm.auto import tqdm

from ..data.polyenv_features import belief_world_events, event_action_history, packets_to_tensors
from .belief_recovery import random_stream_seed
from .flat_experiments import isolated_rng
from .flat_value import EncodedValuePosition, VALUE_PHASES, fit_paired_value_heads
from .mcts_exploration import sample_action_weights
from .mcts_value_replay import _map_seeds


if TYPE_CHECKING:
    from PolyEnv import GameEnv

    from ..planning.turn_plan import TurnPlanLeaf


def _capture_key(context):
    seed, = _map_seeds((context["map_seed"],))
    index, seat, moves = (int(context[key]) for key in ("game_index", "seat", "moves"))
    if index < 0 or seat not in (0, 1) or moves < 0:
        raise ValueError("turn-plan pair requires a valid game, seat and move index")
    return seed, index, seat, moves


def _validate_rebuilt_leaf(leaf, world, player, history):
    """Verify the acting seat and observer-specific inputs of the rebuilt leaf."""
    original = leaf.world.model_request_numpy()
    rebuilt = world.model_request_numpy()
    if (world is leaf.world or world.is_done() or int(world.current_player()) != int(leaf.world.current_player())
            or not np.array_equal(rebuilt["map_tokens"], original["map_tokens"])
            or not np.array_equal(rebuilt["actions"]["action_id"], original["actions"]["action_id"])):
        raise RuntimeError("replaying the detached turn plan changed its leaf")
    # Check the complete encoded policy input, including public score and the
    # originating observer's journal. Raw map equality alone misses both.
    journals = [belief_world_events(branch, leaf.source_events, player, history)
                for branch in (leaf.world, world)]
    tensors = packets_to_tensors([original, rebuilt], torch.device("cpu"), journals)
    histories = [event_action_history(events, history) for events in journals]
    fields = (tensors.global_features, tensors.event_features, tensors.action_categorical,
              tensors.action_continuous, tensors.action_mask)
    if (any(not torch.equal(values[0], values[1]) for values in fields)
            or not all(np.array_equal(a, b) for a, b in zip(*histories, strict=True))):
        raise RuntimeError("replaying the detached turn plan changed model inputs")


def _rollout_rng_seeds(seed, key, repeat):
    return tuple(random_stream_seed(seed, *key, repeat, seat) for seat in (0, 1))


@dataclass
class _Continuation:
    key: tuple[int, ...]
    branch: int
    repeat: int
    leaf: TurnPlanLeaf
    world: GameEnv
    rngs: tuple[np.random.Generator, ...]
    remaining: int


@torch.inference_mode()
def _rollout_values(models, jobs, *, seed, history, temperature, max_actions, batch_size, match_max_moves=None,
                    description="label turn-plan continuations", refill=False):
    """Run seeded continuations, optionally refilling finished slots each tick."""
    if batch_size < 1:
        raise ValueError("continuation batch size must be positive")
    device = next(models[0].parameters()).device
    outcomes = {}
    pending = iter(jobs)
    active: list[_Continuation] = []
    exhausted = False
    with tqdm(total=len(jobs), desc=description, unit="rollout", disable=not jobs) as progress:
        while active or not exhausted:
            finished = 0
            if not exhausted and (not active or (refill and len(active) < batch_size)):
                free = batch_size - len(active)
                group = list(islice(pending, free))
                exhausted = len(group) < free
                for key, branch, repeat, leaf in group:
                    world = leaf.make_world()
                    if repeat == 0:
                        _validate_rebuilt_leaf(leaf, world, key[2], history)
                    remaining = max_actions
                    if match_max_moves is not None:
                        remaining = min(remaining, match_max_moves - key[3] - getattr(leaf, "actions_taken", 0))
                    if remaining <= 0:
                        finished += 1
                        continue
                    # The paired streams follow the game even when its slot changes.
                    rngs = tuple(np.random.default_rng(stream) for stream in _rollout_rng_seeds(seed, key, repeat))
                    active.append(_Continuation(key, branch, repeat, leaf, world, rngs, remaining))
            by_agent = ([], [])
            for rollout in active:
                actor = int(rollout.world.current_player())
                by_agent[int(actor != rollout.key[2])].append(rollout)
            active = []
            for model, group in zip(models, by_agent, strict=True):
                if not group:
                    continue
                packets = [rollout.world.model_request_numpy() for rollout in group]
                journals = [belief_world_events(rollout.world, rollout.leaf.source_events, rollout.key[2], history)
                            for rollout in group]
                tensors = packets_to_tensors(packets, device, journals)
                features, masks = zip(*(event_action_history(events, history) for events in journals), strict=True)
                output = model(
                    tensors.map_tokens, tensors.global_features, tensors.action_categorical,
                    tensors.action_continuous, tensors.action_mask, tensors.event_features,
                    action_history=torch.as_tensor(np.stack(features), dtype=torch.float32, device=device),
                    action_history_mask=torch.as_tensor(np.stack(masks), dtype=torch.bool, device=device),
                    include_belief=False,
                )
                logits = output.policy_logits.float().masked_fill(~tensors.action_mask, -torch.inf)
                probabilities = torch.softmax(logits, dim=-1).cpu().numpy()
                for rollout, packet, weights in zip(group, packets, probabilities, strict=True):
                    actor = int(rollout.world.current_player())
                    ids = np.asarray(packet["actions"]["action_id"])
                    legal_weights = weights[:len(ids)]
                    if not len(ids) or not np.isfinite(legal_weights).all():
                        raise RuntimeError("detached turn-plan rollout produced no finite legal policy")
                    action = int(ids[sample_action_weights(legal_weights, temperature, rollout.rngs[actor])])
                    ok, done, _, winner, _ = rollout.world.step_fast(action)
                    if not ok:
                        raise RuntimeError("detached turn-plan rollout rejected its legal action")
                    rollout.remaining -= 1
                    if done:
                        outcomes[rollout.key, rollout.branch, rollout.repeat] = (
                            0.0 if winner < 0 else (1.0 if winner == rollout.key[2] else -1.0)
                        )
                    if done or rollout.remaining == 0:
                        finished += 1
                    else:
                        active.append(rollout)
            if finished:
                progress.update(finished)
    return outcomes


def label_turn_plan_pairs(candidate, opponent, captures, training, *, visible_action_history,
                          repeats=3, temperature=0.5, max_actions=320, batch_size=8, horizon=2):
    """Label matched leaves with their acting seat's terminal value, using paired streams."""
    if horizon not in (2, 3):
        raise ValueError("turn-plan value labels require horizon 2 or 3")
    if (repeats < 1 or max_actions < 1 or batch_size < 1 or visible_action_history < 0
            or not np.isfinite(temperature) or temperature < 0):
        raise ValueError("invalid turn-plan rollout settings")
    to_root_sign = 1 if horizon == 2 else -1
    jobs = []
    pairs = {}
    seen = set()
    unavailable = 0
    for context, pair in captures:
        key = _capture_key(context)
        if key in seen:
            raise ValueError("duplicate captured turn-plan pair")
        seen.add(key)
        if pair.player != key[2]:
            raise ValueError("turn-plan pair has the wrong acting seat")
        leaves = pair.raw, pair.alternative
        if any(leaf.features is None or leaf.terminal is not None for leaf in leaves):
            unavailable += 1
            continue
        leaf_player = pair.player if horizon == 2 else 1 - pair.player
        for leaf in leaves:
            features = np.asarray(leaf.features)
            if (features.shape != (candidate.config.d_model,) or not np.isfinite(features).all()
                    or leaf.world.is_done() or int(leaf.world.current_player()) != leaf_player):
                raise ValueError("turn-plan value pair requires finite leaves for the expected acting seat")
        pairs[key] = (pair.turn, leaves)
        for repeat in range(repeats):
            jobs.extend((key, branch, repeat, leaf) for branch, leaf in enumerate(leaves))

    modes = candidate.training, opponent.training
    try:
        candidate.eval()
        opponent.eval()
        with isolated_rng():
            outcomes = _rollout_values(
                (candidate, opponent), jobs, seed=training.seed, history=visible_action_history,
                temperature=temperature, max_actions=max_actions, batch_size=batch_size,
                match_max_moves=training.max_moves,
            )
    finally:
        candidate.train(modes[0])
        opponent.train(modes[1])

    examples = []
    rows = []
    for key, (turn, leaves) in pairs.items():
        per_repeat = [[outcomes.get((key, branch, repeat)) for branch in range(2)] for repeat in range(repeats)]
        complete = [scores for scores in per_repeat if all(score is not None for score in scores)]
        targets = np.asarray(complete).mean(axis=0).tolist() if complete else None
        if targets is not None:
            phase = VALUE_PHASES[0 if turn < 20 else 1 if turn < 60 else 2]
            examples.extend(EncodedValuePosition(np.asarray(leaf.features, dtype=np.float32).copy(),
                                                 turn, to_root_sign * float(target), key, phase,
                                                 to_root_sign=to_root_sign)
                            for leaf, target in zip(leaves, targets, strict=True))
        rows.append({"key": key, "terminal_scores": per_repeat, "paired_targets": targets,
                     "completed_repeats": len(complete)})
    return examples, {
        "horizon": horizon, "value_to_root_sign": to_root_sign, "terminal_scores_perspective": "root_seat",
        "captured_pairs": len(seen), "unavailable_leaf_pairs": unavailable, "rollout_pairs": len(pairs),
        "labelled_pairs": len(examples) // 2, "completed_rollout_pairs": sum(row["completed_repeats"] for row in rows),
        "informative_pairs": sum(row["paired_targets"] is not None and row["paired_targets"][0] != row["paired_targets"][1]
                                 for row in rows), "rollouts": rows,
    }


_REPLAY_SCHEMA = 1
THIRD_TURN_REPLAY_SOURCE = "detached_after_own_followup"


def _identity(identity):
    stable = json.loads(json.dumps(identity, sort_keys=True, allow_nan=False))
    if int(stable["feature_width"]) < 1:
        raise ValueError("turn-plan replay requires a positive feature width")
    return stable


def _metadata(archive, identity):
    metadata = json.loads(str(archive["metadata"].item()))
    if metadata["schema"] != _REPLAY_SCHEMA or metadata["identity"] != _identity(identity):
        raise ValueError("turn-plan replay identity or schema differs from this run")
    attempted = _map_seeds(metadata["attempted_map_seeds"])
    reserved = _map_seeds(metadata["reserved_map_seeds"])
    if attempted & reserved:
        raise ValueError("turn-plan replay overlaps its held-out maps")
    return attempted, reserved


def turn_plan_replay_maps(path, *, identity):
    """Read historical map reservations without inflating feature arrays."""
    path = Path(path)
    if not path.exists():
        return set(), set()
    with np.load(path, allow_pickle=False) as archive:
        return _metadata(archive, identity)


def _checked_pairs(examples: Iterable[EncodedValuePosition], feature_width=None, *, to_root_sign=1):
    pairs = {}
    for row in examples:
        if not isinstance(row, EncodedValuePosition) or row.game_key is None or len(row.game_key) != 4:
            raise ValueError("turn-plan replay requires rows keyed by map, game, seat and move")
        key = row.game_key
        if (not all(isinstance(value, (int, np.integer)) for value in key)
                or key[1] < 0 or key[2] not in (0, 1) or key[3] < 0):
            raise ValueError("turn-plan replay has an invalid pair key")
        _map_seeds((key[0],))
        feature = np.asarray(row.features)
        if (feature.ndim != 1 or not np.isfinite(feature).all()
                or (feature_width is not None and feature.shape != (feature_width,))
                or row.phase not in VALUE_PHASES or not isinstance(row.turn, (int, np.integer))
                or not 0 <= row.turn <= 2**31 - 1 or not -1.0 <= row.return_target <= 1.0
                or row.to_root_sign != to_root_sign or row.gap_weight != 1 or row.supervision_weight != 1):
            raise ValueError("turn-plan replay contains malformed value data")
        pairs.setdefault(key, []).append(row)
    if any(len(pair) != 2 or pair[0].phase != pair[1].phase or pair[0].turn != pair[1].turn
           or np.shape(pair[0].features) != np.shape(pair[1].features) for pair in pairs.values()):
        raise ValueError("turn-plan replay requires two aligned leaves per pair")
    return pairs


def _capacity_pairs(capacity):
    if capacity < 2:
        raise ValueError("turn-plan replay needs capacity for both branches")
    return capacity // 2


def _replay_to_root_sign(identity):
    return -1 if identity.get("feature_source") == THIRD_TURN_REPLAY_SOURCE else 1


def load_turn_plan_replay(path, *, identity, reserved_map_seeds=(), capacity=4096):
    limit = _capacity_pairs(capacity)
    path = Path(path)
    if not path.exists():
        return []
    width = int(_identity(identity)["feature_width"])
    with np.load(path, allow_pickle=False) as archive:
        attempted, _ = _metadata(archive, identity)
        if attempted & _map_seeds(reserved_map_seeds):
            raise ValueError("turn-plan replay attempted maps reserved by this run")
        keys, features, targets, turns, phases = (archive[name] for name in ("keys", "features", "targets", "turns", "phases"))
    count = len(keys)
    if (keys.shape != (count, 4) or features.shape != (count, 2, width) or targets.shape != (count, 2)
            or turns.shape != (count,) or phases.shape != (count,)
            or not all(np.issubdtype(array.dtype, np.integer) for array in (keys, turns, phases))
            or np.any((phases < 0) | (phases >= len(VALUE_PHASES))) or not set(keys[:, 0]) <= attempted):
        raise ValueError("turn-plan replay arrays have incompatible shapes or formats")
    to_root_sign = _replay_to_root_sign(identity)
    rows = [EncodedValuePosition(feature, int(turn), float(target), tuple(map(int, key)), VALUE_PHASES[int(phase)],
                                to_root_sign=to_root_sign)
            for key, pair_features, pair_targets, turn, phase in zip(keys, features, targets, turns, phases, strict=True)
            for feature, target in zip(pair_features, pair_targets, strict=True)]
    _checked_pairs(rows, width, to_root_sign=to_root_sign)
    return rows[-2 * limit:]


def save_turn_plan_replay(path, examples, *, identity, capacity=4096,
                          attempted_map_seeds=(), reserved_map_seeds=()):
    """Merge complete pairs and preserve the history of evicted maps atomically."""
    path = Path(path)
    limit = _capacity_pairs(capacity)
    stable_identity = _identity(identity)
    width = int(stable_identity["feature_width"])
    to_root_sign = _replay_to_root_sign(stable_identity)

    def generation():
        try:
            stat = path.stat()
        except FileNotFoundError:
            return None
        return stat.st_ino, stat.st_mtime_ns, stat.st_size

    original = generation()
    pairs = _checked_pairs(load_turn_plan_replay(path, identity=stable_identity, capacity=capacity), width,
                           to_root_sign=to_root_sign)
    for key, pair in _checked_pairs(examples, width, to_root_sign=to_root_sign).items():
        prior = pairs.get(key)
        if prior is not None and any(
            a.turn != b.turn or a.phase != b.phase or a.return_target != b.return_target
            or not np.array_equal(a.features, b.features) for a, b in zip(prior, pair, strict=True)
        ):
            raise ValueError("turn-plan replay has conflicting labels for one pair")
        pairs[key] = pair
    attempted, reserved = turn_plan_replay_maps(path, identity=stable_identity)
    attempted.update(_map_seeds(attempted_map_seeds))
    attempted.update(key[0] for key in pairs)
    reserved.update(_map_seeds(reserved_map_seeds))
    if attempted & reserved:
        raise ValueError("turn-plan replay overlaps held-out maps")
    retained = list(pairs.items())[-limit:]
    metadata = {"schema": _REPLAY_SCHEMA, "identity": stable_identity,
                "attempted_map_seeds": sorted(attempted), "reserved_map_seeds": sorted(reserved)}
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(descriptor, "wb") as stream:
            np.savez_compressed(
                stream, metadata=np.asarray(json.dumps(metadata, allow_nan=False, sort_keys=True)),
                keys=np.asarray([key for key, _ in retained], dtype=np.int64).reshape(-1, 4),
                features=np.asarray([[row.features for row in pair] for _, pair in retained], dtype=np.float32)
                .reshape(-1, 2, width),
                targets=np.asarray([[row.return_target for row in pair] for _, pair in retained], dtype=np.float32)
                .reshape(-1, 2),
                turns=np.asarray([pair[0].turn for _, pair in retained], dtype=np.int32),
                phases=np.asarray([VALUE_PHASES.index(pair[0].phase) for _, pair in retained], dtype=np.int8),
            )
            stream.flush()
            os.fsync(stream.fileno())
        if generation() != original:
            raise RuntimeError("turn-plan replay changed on disk; reload before saving")
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return {"pairs": len(retained), "attempted_map_seeds": sorted(attempted), "reserved_map_seeds": sorted(reserved)}


def fit_turn_plan_value(candidate, replay: Sequence[EncodedValuePosition], selection: Sequence[EncodedValuePosition],
                        settings, *, seed, difference_weight=1.0, minimum_informative_pairs=4):
    """Select a new value head by plan preference on independent maps."""
    if (settings.value_batch_size < 2 or not np.isfinite(difference_weight)
            or difference_weight <= 0 or minimum_informative_pairs < 1):
        raise ValueError("paired turn-plan value fit requires two rows, positive gap weight and informative pairs")
    train_pairs = _checked_pairs(replay, candidate.config.d_model)
    held_pairs = _checked_pairs(selection, candidate.config.d_model)
    if {key[0] for key in train_pairs} & {key[0] for key in held_pairs}:
        raise ValueError("turn-plan training and selection maps must be disjoint")

    def informative(pairs):
        return [key for key, pair in pairs.items() if pair[0].return_target != pair[1].return_target]

    train_info, held_info = informative(train_pairs), informative(held_pairs)
    report = {"train_pairs": len(train_pairs), "selection_pairs": len(held_pairs),
              "train_informative_pairs": len(train_info), "selection_informative_pairs": len(held_info),
              "updates": 0, "selected_updates": 0, "reason": "insufficient_informative_pairs"}
    if (min(len(train_info), len(held_info)) < minimum_informative_pairs
            or min(len({key[0] for key in keys}) for keys in (train_info, held_info)) < 2):
        return None, report

    best = None
    reference = None
    updates = 0

    def record(_, step, numbers):
        nonlocal best, reference, updates
        measured = numbers["selection"]
        updates = max(updates, step)
        if not measured["valid"] or measured["preference_accuracy"] is None:
            return
        rank = measured["preference_accuracy"], -measured["gap_rmse"], -measured["value_mse"]
        if step == 0:
            reference = rank
            report["before"] = measured
        elif reference is not None and rank > reference and (best is None or rank > best[0]):
            best = rank, deepcopy(candidate.value_head.state_dict()), step, measured

    was_training = candidate.training
    try:
        fit_paired_value_heads(
            candidate, replay, selection, settings, seed=seed, difference_weight=difference_weight,
            loss_variants=("mse_delta",), preserve_reference=True, update_callback=record,
        )
    finally:
        candidate.train(was_training)
    report["updates"] = updates
    report.update(reason="selection_not_improved", after=report.get("before"))
    if best is None:
        return None, report
    _, head, step, measured = best
    report.update(reason="selection_improved", after=measured, selected_updates=step)
    return head, report
