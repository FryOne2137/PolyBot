"""Fit and gate a value head before the MCTS policy curriculum."""

from __future__ import annotations

from collections.abc import Collection
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from uuid import uuid4

import numpy as np
import torch

from ..infrastructure.model_io import load_model, save_model
from ..planning.turn_reply import TurnReplyConfig
from .flat_experiments import FlatImprovements, isolated_rng, model_fingerprint
from .flat_value import VALUE_PHASES, fit_value_head
from .mcts_leaf_value import collect_mcts_leaf_value_positions
from .mcts_value_replay import (
    ValueReplay,
    collect_value_replay_games,
    read_value_replay_seed_history,
    value_replay_identity,
)
from .mcts_value_stage_arena import evaluate_gameplay_value_stage


@dataclass(frozen=True)
class MCTSValueStage:
    replay_path: Path
    value_only: bool = False
    collection_games: int = 64
    selection_games: int = 16
    arena_games: int = 24
    accepted_search_games: int = 16
    positions_per_game: int = 12
    leaf_roots: int = 12
    leaf_repeats: int = 3
    replay_capacity: int = 16_384
    updates: int = 96
    batch_size: int = 64
    learning_rate: float = 0.00005
    benchmark_scale: float = 0.25
    minimum_arena_maps: int = 8
    minimum_gain: float = 0.02
    leaf_selection_roots: int = 0

    def __post_init__(self):
        sizes = (self.collection_games, self.selection_games, self.arena_games)
        if any(size < 4 or size % 2 for size in sizes):
            raise ValueError("MCTS value collection, selection and arena need at least two paired maps each")
        if self.accepted_search_games < 0 or self.accepted_search_games % 2:
            raise ValueError("accepted search games must be zero or a positive even count")
        if not 2 <= self.minimum_arena_maps <= self.arena_games // 2:
            raise ValueError("minimum value arena maps must be between two and half the arena game count")
        if (self.positions_per_game < len(VALUE_PHASES) or min(self.leaf_roots, self.leaf_selection_roots) < 0
                or self.leaf_repeats < 1):
            raise ValueError("value collection requires all game phases and a valid leaf budget")
        if self.replay_capacity < 2 or not 1 <= self.batch_size <= self.replay_capacity or self.updates < 1:
            raise ValueError("value updates and batch size must fit the replay capacity")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("value learning rate must be finite and positive")
        if not 0 < self.benchmark_scale <= 1 or not 0 <= self.minimum_gain <= 1:
            raise ValueError("value benchmark scale must be in (0, 1] and margin must be in [0, 1]")


def _fingerprint(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _frozen_fingerprint(model) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        if name.startswith("value_head."):
            continue
        digest.update(name.encode())
        digest.update(str((value.shape, value.dtype)).encode())
        digest.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _read_manifest(path: Path) -> dict:
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return manifest if isinstance(manifest, dict) else {}


def _save_manifest(path: Path, manifest: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        temporary.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _fresh_map_seed(preferred: int, games: int, excluded: Collection[int]) -> int:
    """Choose one contiguous paired-map block without wrapping inside it."""
    maps = games // 2
    limit = (1 << 31) - maps
    candidate = (int(preferred) - 1) % (limit - 1) + 1
    first = candidate
    for _ in range(2):
        for seed in sorted(excluded):
            if candidate <= seed < candidate + maps:
                candidate = seed + 1
        if candidate < limit:
            return candidate
        candidate = 1
        if first == 1:
            break
    raise ValueError("cannot allocate a disjoint schedule for the MCTS value stage")


def _mixed_value_rows(terminal, simulated, seed):
    """Keep simulated leaves to at most one fourth in each phase."""
    rng = np.random.default_rng(seed)
    rows = list(terminal)
    for phase in VALUE_PHASES:
        phase_leaves = [row for row in simulated if row.phase == phase]
        limit = min(sum(row.phase == phase for row in terminal) // 3, len(phase_leaves))
        if limit:
            rows.extend(phase_leaves[index] for index in rng.choice(len(phase_leaves), limit, replace=False))
    return rows


def _leaf_root_sample(probes, limit, seed):
    rng = np.random.default_rng(seed)
    seen = 0

    def remember_probe(example, position, prefix):
        nonlocal seen
        seen += 1
        slot = seen - 1 if seen <= limit else int(rng.integers(seen))
        if slot < limit:
            probe = (example, position, tuple(prefix))
            if slot == len(probes):
                probes.append(probe)
            else:
                probes[slot] = probe

    return remember_probe


@isolated_rng()
def run_mcts_value_stage(
    candidate,
    opponent,
    model_config,
    training,
    mcts,
    settings: MCTSValueStage,
    *,
    evaluation_seed: int,
    league_evaluation_maps: Collection[int],
    league_training_maps: Collection[int],
    checkpoint_dir: Path,
    checkpoint_prefix: str,
    opponent_value_scale: float,
    num_envs: int,
    num_threads: int | None,
    visible_action_history: int,
    max_pending_leaves: int,
    belief_retries: int,
    belief_recovery_cycles: int,
    run,
    turn_reply: TurnReplyConfig | None = None,
    belief_action_mode: str = "strict",
) -> dict:
    """Fit only the head and keep an update after a separate gameplay arena."""
    identity = value_replay_identity(candidate, training, visible_action_history=visible_action_history)
    reply_options = {}
    sampling_options = {}
    if turn_reply is not None:
        # Match the trained hybrid's main tree and isolate its on-policy returns.
        reply_options.update(turn_reply=turn_reply, prior_scale=1.0, belief_action_mode=belief_action_mode)
        sampling_options["turn_starts_only"] = True
        identity["turn_reply_collection"] = {
            "version": 1,
            "configuration": asdict(turn_reply),
            "sampling": "turn_starts",
            "raw_sampling": "turn_starts",
            "prior_scale": reply_options["prior_scale"],
            "belief_action_mode": belief_action_mode,
            "replace_incomplete": False,
        }
    tag = _fingerprint(identity)[:16]
    root = settings.replay_path
    terminal_path = root.with_name(f"{root.stem}-{tag}{root.suffix}")
    marker = terminal_path.with_suffix(terminal_path.suffix + ".approved.json")
    frozen_candidate = _frozen_fingerprint(candidate)
    protocol = {
        "version": 1,
        "candidate": frozen_candidate,
        "opponent": model_fingerprint(opponent),
        "opponent_scale": opponent_value_scale,
        "scale": settings.benchmark_scale,
        "mcts": vars(mcts),
        "max_pending_leaves": max_pending_leaves,
        "belief_retries": belief_retries,
        "belief_recovery_cycles": belief_recovery_cycles,
        "max_moves": training.max_moves,
    }
    if turn_reply is not None:
        protocol["turn_reply_collection"] = {
            **identity["turn_reply_collection"],
            "positions_per_game": settings.positions_per_game,
            "arena_games": settings.arena_games,
            "minimum_arena_maps": settings.minimum_arena_maps,
            "minimum_gain": settings.minimum_gain,
        }
    arena_protocol = _fingerprint(protocol)
    origin_head = model_fingerprint(candidate.value_head)
    approved_path = None
    approved = _read_manifest(marker)
    if (
        approved.get("arena_protocol") == arena_protocol
        and origin_head in {approved.get("origin_head"), approved.get("head")}
        and isinstance(approved.get("checkpoint"), str)
        and Path(approved["checkpoint"]).is_file()
    ):
        frozen_approved, saved_config = load_model(Path(approved["checkpoint"]), next(candidate.parameters()).device)
        if (
            saved_config == model_config
            and _frozen_fingerprint(frozen_approved) == frozen_candidate
            and model_fingerprint(frozen_approved.value_head) == approved["head"]
        ):
            candidate.value_head.load_state_dict(frozen_approved.value_head.state_dict())
            approved_path = approved["checkpoint"]
            origin_head = approved["origin_head"]
        del frozen_approved
    old_head = deepcopy(candidate.value_head.state_dict())
    protected = set(league_evaluation_maps)
    terminal = ValueReplay(
        terminal_path, identity=identity, capacity=settings.replay_capacity, reserved_map_seeds=protected,
    )
    loaded = terminal.load()
    used_training = terminal.attempted_map_seeds
    previous_held_out = terminal.evaluation_map_seeds
    for path in root.parent.glob(f"{root.stem}-????????????????{root.suffix}"):
        if path != terminal_path:
            tried, held_out = read_value_replay_seed_history(path)
            used_training.update(tried)
            previous_held_out.update(held_out)
    if overlap := (protected | previous_held_out) & used_training:
        raise ValueError(f"value replay history overlaps held-out maps: {sorted(overlap)[:8]}")
    unavailable = set(league_training_maps) | protected | used_training | previous_held_out
    selection_seed = _fresh_map_seed(evaluation_seed + 527_000_019, settings.selection_games, unavailable)
    selection_maps = set(range(selection_seed, selection_seed + settings.selection_games // 2))
    arena_seed = _fresh_map_seed(evaluation_seed + 550_000_031, settings.arena_games, unavailable | selection_maps)
    arena_maps = tuple(range(arena_seed, arena_seed + settings.arena_games // 2))
    protected.update(previous_held_out | selection_maps | set(arena_maps))
    terminal.reserve_evaluation_maps(protected)
    terminal.save()
    # Save the held-out reservation before any new collection or evaluation.
    # A restart with the same seed cannot turn those maps into training data.
    pool = dict(
        num_envs=num_envs,
        num_threads=num_threads,
        visible_action_history=visible_action_history,
        max_pending_leaves=max_pending_leaves,
        opponent_value_scale=opponent_value_scale,
        belief_retries=belief_retries,
    )
    run.write_config(
        settings=settings, training=training, mcts=mcts, arena_maps=arena_maps,
        selection_maps=sorted(selection_maps), frozen_encoder=tag, arena_protocol=arena_protocol,
        **reply_options,
    )
    probes = []
    unavailable = protected | set(league_training_maps) | used_training

    def collect_training(source, games, preferred_seed, scale, callback=None, **collection_options):
        batches = []
        batch_games = max(4, 4 * (num_envs // 2))
        for start in range(0, games, batch_games):
            requested = min(batch_games, games - start)
            excluded = unavailable | terminal.attempted_map_seeds
            seed = _fresh_map_seed(preferred_seed + start // 2, requested, excluded)
            rows, result = collect_value_replay_games(
                candidate, opponent, replace(training, seed=seed), mcts, requested,
                source=source, leaf_value_scale=scale, excluded_map_seeds=excluded,
                positions_per_game=settings.positions_per_game, label=f"MCTS value {source} collection",
                position_callback=callback, **pool, **collection_options,
            )
            terminal.extend(rows, collection=result)
            terminal.save()
            batches.append(result)
        return {
            "valid": all(batch["valid"] for batch in batches),
            "terminal_games": sum(batch["terminal_games"] for batch in batches),
            "planned_games": games,
            "batches": batches,
        }

    collection = {"raw": collect_training(
        "raw", settings.collection_games, training.seed + 50_000_021, 0.0,
        _leaf_root_sample(probes, settings.leaf_roots, training.seed) if settings.leaf_roots else None,
        **sampling_options,
    )}
    if settings.accepted_search_games and (approved_path or turn_reply is not None):
        source = "approved_search" if approved_path else "zero_search"
        search_collection_options = {} if turn_reply is None else {
            **reply_options, "belief_recovery_cycles": belief_recovery_cycles,
            "turn_reply_value_scale": 1.0 if approved_path else 0.0,
            "replace_incomplete": False,
        }
        collection[source] = collect_training(
            "mcts", settings.accepted_search_games, training.seed + 130_000_032,
            settings.benchmark_scale if approved_path else 0.0, **search_collection_options,
        )
    leaf_options = dict(positions_per_game=2, repeats=settings.leaf_repeats,
                        leaf_value_scale=settings.benchmark_scale if approved_path else 0.0, **pool)
    simulated = []
    if probes:
        simulated, leaf_report = collect_mcts_leaf_value_positions(
            candidate, opponent, training, mcts, probes, **leaf_options,
        )
    else:
        leaf_report = {"positions": 0, "reason": "no_collected_roots"}
    selection_probes = []
    selection_training = replace(training, seed=selection_seed)
    validation, validation_report = collect_value_replay_games(
        candidate, opponent, selection_training, mcts, settings.selection_games,
        source="raw", leaf_value_scale=0.0, excluded_map_seeds=(
            (protected - selection_maps) | used_training | terminal.attempted_map_seeds | set(league_training_maps)
        ),
        positions_per_game=settings.positions_per_game, label="MCTS value selection",
        replace_incomplete=False, **pool, **sampling_options,
        **({"position_callback": _leaf_root_sample(selection_probes, settings.leaf_selection_roots, selection_seed)}
           if settings.leaf_selection_roots else {}),
    )
    raw_selection_complete = (
        validation_report.get("valid", False)
        and len({row.game_key[0] for row in validation}) >= 2
    )
    fit_selection_valid = raw_selection_complete and {row.phase for row in validation} >= set(VALUE_PHASES)
    validation_source = "mcts_value_terminal_holdout"
    leaf_selection = None
    if settings.leaf_selection_roots:
        fit_selection_valid = False
        selected_leaves, leaf_selection = [], {}
        labelled_maps = set()
        leaf_reason = "invalid_raw_selection" if not raw_selection_complete else "no_collected_roots"
        if raw_selection_complete and selection_probes:
            selected_leaves, leaf_selection = collect_mcts_leaf_value_positions(
                candidate, opponent, selection_training, mcts, selection_probes,
                label="MCTS value selection leaves", **leaf_options,
            )
            labelled_maps = {row.game_key[0] for row in selected_leaves}
            if labelled_maps - selection_maps:
                raise RuntimeError("MCTS leaf selection returned labels outside its held-out maps")
            if len(selected_leaves) < 8:
                leaf_reason = "insufficient_leaf_positions"
            elif len(labelled_maps) < 2:
                leaf_reason = "insufficient_leaf_maps"
            else:
                fit_selection_valid = True
                leaf_reason = "native_leaf_selection"
                validation = selected_leaves
                validation_source = "mcts_value_native_leaf_holdout"
        leaf_selection = {
            **leaf_selection, "positions": len(selected_leaves), "source_roots": len(selection_probes),
            "labelled_maps": len(labelled_maps),
            "validation_source": validation_source if fit_selection_valid else None,
            "reason": leaf_reason,
        }
        run.event("mcts_value_leaf_selection", **leaf_selection)
        print(f"MCTS value leaf selection | positions={leaf_selection['positions']} | "
              f"maps={leaf_selection['labelled_maps']} | reason={leaf_reason}", flush=True)
    terminal_rows = terminal.snapshot()
    training_rows = _mixed_value_rows(terminal_rows, simulated, training.seed)
    report = {
        "accepted": False,
        "checkpoint": approved_path,
        "active_scale": settings.benchmark_scale if approved_path else None,
        "collection": collection,
        "leaves": leaf_report,
        "selection": validation_report,
        "replay_loaded": loaded,
        "terminal_replay": terminal.summary(),
        "training_map_seeds": sorted(used_training | terminal.attempted_map_seeds),
        "reserved_map_seeds": sorted(protected),
        "sampled_leaf_positions": len(training_rows) - len(terminal_rows),
        "reason": ("insufficient_native_leaf_selection" if leaf_selection is not None and raw_selection_complete
                   else "insufficient_terminal_selection"),
    }
    if leaf_selection is not None:
        report["leaf_selection"] = leaf_selection
    if turn_reply is not None:
        report["turn_reply_collection"] = identity["turn_reply_collection"]
    if fit_selection_valid:
        fit_settings = FlatImprovements(
            value_updates=settings.updates, value_batch_size=settings.batch_size,
            value_learning_rate=settings.learning_rate, value_fit_backoffs=0,
            value_validation_games=settings.selection_games,
            value_capacity=settings.replay_capacity,
        )
        keep = False
        try:
            fit = fit_value_head(
                candidate, training, training_rows, validation, fit_settings, seed=training.seed,
                validation_source=validation_source, keep_best_update=True,
            )
            report.update(fit=fit, reason=fit["reason"])
            if fit["kept"]:
                arena = evaluate_gameplay_value_stage(
                    candidate, opponent, replace(training, seed=arena_seed), mcts, arena_maps,
                    old_head=old_head, new_head=deepcopy(candidate.value_head.state_dict()),
                    leaf_value_scale=settings.benchmark_scale, opponent_value_scale=opponent_value_scale,
                    min_paired_maps=settings.minimum_arena_maps, min_gain=settings.minimum_gain,
                    max_envs=num_envs, num_threads=num_threads, visible_action_history=visible_action_history,
                    max_pending_leaves=max_pending_leaves, belief_retries=belief_retries,
                    belief_recovery_cycles=belief_recovery_cycles,
                    excluded_map_seeds=used_training | terminal.attempted_map_seeds | set(league_training_maps),
                    **reply_options,
                )
                report.update(arena=arena, reason=arena["reason"])
                if arena["accepted"]:
                    destination = checkpoint_dir / f"{checkpoint_prefix}-value-accepted-{uuid4().hex[:12]}.pt"
                    save_model(destination, candidate, model_config)
                    _save_manifest(marker, {
                        "arena_protocol": arena_protocol, "origin_head": origin_head,
                        "head": model_fingerprint(candidate.value_head), "checkpoint": str(destination.resolve()),
                    })
                    report.update(accepted=True, checkpoint=str(destination.resolve()), active_scale=settings.benchmark_scale)
                    keep = True
        finally:
            if not keep:
                candidate.value_head.load_state_dict(old_head)
    run.event("mcts_value_decision", accepted=report["accepted"], reason=report["reason"],
              checkpoint=report["checkpoint"])
    run.log(
        terminal_replay_positions=len(terminal_rows),
        leaf_positions=len(simulated),
        leaf_positions_used=len(training_rows) - len(terminal_rows),
        updates=(report.get("fit") or {}).get("updates", 0),
        accepted=report["accepted"],
    )
    run.finish(report, plots=False)
    return report
