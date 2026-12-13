"""Fit targets from terminal rollouts of the hypothetical worlds searched by MCTS."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import torch
from tqdm.auto import tqdm

from ..config import MCTSConfig, TrainingConfig
from ..data.polyenv_features import (
    action_features,
    belief_world_events,
    bounded_visible_events,
    event_action_history,
    event_summary,
    global_features_from_obs,
    native_batch_to_tensors,
    packets_to_tensors,
)
from ..evaluation.mcts_diagnostics import _diagnostic_search, _ReplayPosition, _replay_positions
from ..models.policy_value_belief import PolicyValueBeliefNet
from .belief_recovery import BeliefRecoveryRequired, random_stream_seed
from .flat_value import EncodedValuePosition, VALUE_PHASES
from .mcts_exploration import sample_action_weights
from .routed_self_play_pool import _evaluation_search_with_recovery, _slice_rows


_Source = tuple[EncodedValuePosition, _ReplayPosition, Sequence[int]]


@dataclass(frozen=True)
class _ObservedLeaf:
    particle: int
    packet: dict[str, np.ndarray]
    features: np.ndarray


@dataclass(frozen=True)
class _DetachedLeaf:
    source: Any
    tokens: np.ndarray
    source_events: dict[str, np.ndarray]
    action: int
    player: int
    particle: int
    position: _ReplayPosition
    turn: int
    phase: str
    features: np.ndarray
    copy_after_action: bool

    def starting_world(self):
        # Rebuild from the exact submitted tokens for each repeat. A scalar
        # clone of a detached engine state need not retain the score anchor.
        world = self.source.make_belief_env(self.tokens, perspective=self.position.player)
        ok, done, *_ = world.step_fast(self.action)
        if not ok or done or int(world.current_player()) != self.player:
            raise RuntimeError("an accepted hypothetical leaf did not replay its branch")
        return world.clone() if self.copy_after_action else world


def _scalar_root(training: TrainingConfig, position: _ReplayPosition, prefix: Sequence[int]):
    from PolyEnv import GameEnv

    world = GameEnv(
        seed=position.seed, map_size=training.map_size, map_type=training.map_type,
        players=training.player_tribes,
    )
    for action in prefix[:position.prefix_length]:
        ok, done, *_ = world.step_fast(int(action))
        if not ok or done:
            raise RuntimeError("a saved raw root prefix is invalid in the scalar game")
    if int(world.current_player()) != position.player:
        raise RuntimeError("a saved raw root replayed from the wrong perspective")
    return world


def _same_leaf_packet(
    world: Any, scalar: dict, expected: _ObservedLeaf, source_events: dict, source_player: int,
    history: int, training: TrainingConfig,
) -> bool | None:
    """Return whether a copy is required, or None for a different leaf."""
    native = expected.packet
    mask = native["action_mask"][0].astype(bool)
    if not (
        np.array_equal(scalar["map_tokens"], native["map_tokens"][0])
        and np.array_equal(scalar["actions"]["action_id"], native["action_id"][0, mask])
    ):
        return None
    tensors = native_batch_to_tensors(native, torch.device("cpu"), training.map_size, training.map_type)
    categorical, continuous = action_features(scalar["actions"])
    events = belief_world_events(world, source_events, source_player, history)
    actions, action_mask = event_action_history(events, history)
    if not (
        np.array_equal(categorical, tensors.action_categorical[0, mask].numpy())
        and np.array_equal(continuous, tensors.action_continuous[0, mask].numpy())
        and np.array_equal(actions, tensors.action_history[0].numpy())
        and np.array_equal(action_mask, tensors.action_history_mask[0].numpy())
        and np.array_equal(event_summary(events, max_events=history), tensors.event_features[0].numpy())
    ):
        return None
    expected_globals = tensors.global_features[0].numpy()
    if np.array_equal(global_features_from_obs(scalar["obs"]), expected_globals):
        return False
    # Older patched engine copies made at a native tree transition discard
    # the public score anchor. Match the exact input using the same public
    # GameEnv copy operation while preserving the hypothetical game state.
    copied = world.clone().model_request_numpy()
    return True if np.array_equal(global_features_from_obs(copied["obs"]), expected_globals) else None


def _resolve_leaves(
    source, position, example, request, observed, worlds, history, training, limit, counts,
) -> list[_DetachedLeaf]:
    """Recover a unique native depth-one action from its full public packet."""
    events = bounded_visible_events(source, history)
    legal_actions = request["action_id"][0, request["action_mask"][0].astype(bool)]
    if not np.array_equal(source.legal_action_ids_fast(), legal_actions):
        raise RuntimeError("the scalar raw root has a different legal action list")
    matched: list[_DetachedLeaf] = []
    for particle in dict.fromkeys(leaf.particle for leaf in observed):
        pending = [leaf for leaf in observed if leaf.particle == particle]
        tokens = np.ascontiguousarray(worlds[particle], dtype=np.int32)
        by_leaf: list[list[tuple[int, bool]]] = [[] for _ in pending]
        for action in legal_actions:
            child = source.make_belief_env(tokens, perspective=position.player)
            ok, done, *_ = child.step_fast(int(action))
            if not ok or done:
                continue
            packet = child.model_request_numpy()
            for index, leaf in enumerate(pending):
                copy_after_action = _same_leaf_packet(child, packet, leaf, events, position.player, history, training)
                if copy_after_action is not None:
                    by_leaf[index].append((int(action), copy_after_action))
        for leaf, actions in zip(pending, by_leaf, strict=True):
            if len(actions) != 1:
                counts["ambiguous_leaves" if actions else "unmatched_leaves"] += 1
                continue
            action, copy_after_action = actions[0]
            if any(row.action == action and np.array_equal(row.tokens, tokens) for row in matched):
                counts["duplicate_leaves"] += 1
                continue
            turn = int(leaf.packet["state"][0, 0])
            phase = example.phase or VALUE_PHASES[0 if turn < 20 else 1 if turn < 60 else 2]
            matched.append(_DetachedLeaf(
                source, tokens, events, action, int(leaf.packet["to_play"][0]), particle,
                position, turn, phase, leaf.features, copy_after_action,
            ))
            if len(matched) >= limit:
                return matched
    return matched


@torch.inference_mode()
def _finish_rollouts(
    leaves: Sequence[_DetachedLeaf],
    models: tuple[PolicyValueBeliefNet, PolicyValueBeliefNet],
    training: TrainingConfig,
    history: int,
    repeats: int,
    temperature: float,
    batch_size: int,
) -> list[list[float | None]]:
    device = next(models[0].parameters()).device
    outcomes: list[list[float | None]] = [[None] * repeats for _ in leaves]
    jobs = [(index, repeat) for index in range(len(leaves)) for repeat in range(repeats)]
    for start in range(0, len(jobs), batch_size):
        group = jobs[start:start + batch_size]
        worlds = [leaves[index].starting_world() for index, _ in group]
        active = np.ones(len(group), dtype=bool)
        horizon = np.array([
            max(0, training.max_moves - leaves[index].position.prefix_length - 1) for index, _ in group
        ])
        rngs = [
            [
                np.random.default_rng(random_stream_seed(
                    training.seed, leaves[index].position.seed, leaves[index].position.player,
                    leaves[index].position.prefix_length, leaves[index].action,
                    leaves[index].particle, repeat, player,
                ))
                for player in range(2)
            ]
            for index, repeat in group
        ]
        for step in range(int(horizon.max(initial=0))):
            active &= step < horizon
            if not active.any():
                break
            rows_by_agent: dict[int, list[int]] = {0: [], 1: []}
            for row in np.flatnonzero(active):
                leaf = leaves[group[row][0]]
                actor = int(worlds[row].current_player())
                rows_by_agent[int(actor != leaf.position.player)].append(int(row))
            for agent, rows in rows_by_agent.items():
                if not rows:
                    continue
                packets = [worlds[row].model_request_numpy() for row in rows]
                events = [
                    belief_world_events(worlds[row], leaves[group[row][0]].source_events,
                                  leaves[group[row][0]].position.player, history)
                    for row in rows
                ]
                tensors = packets_to_tensors(packets, device, include_event_summary=False)
                histories, masks = zip(*(event_action_history(event, history) for event in events), strict=True)
                output = models[agent](
                    tensors.map_tokens, tensors.global_features, tensors.action_categorical,
                    tensors.action_continuous, tensors.action_mask,
                    torch.as_tensor(np.stack([event_summary(event, max_events=history) for event in events]), device=device),
                    action_history=torch.as_tensor(np.stack(histories), dtype=torch.float32, device=device),
                    action_history_mask=torch.as_tensor(np.stack(masks), dtype=torch.bool, device=device),
                    include_belief=False,
                )
                policies = torch.softmax(output.policy_logits.float(), dim=-1).cpu().numpy()
                for row, packet, policy in zip(rows, packets, policies, strict=True):
                    ids = packet["actions"]["action_id"]
                    actor = int(worlds[row].current_player())
                    action = int(ids[sample_action_weights(policy[:len(ids)], temperature, rngs[row][actor])])
                    ok, done, _, winner, _ = worlds[row].step_fast(action)
                    if not ok:
                        raise RuntimeError("raw continuation selected an illegal action in the hypothetical world")
                    if done:
                        index, repeat = group[row]
                        active[row] = False
                        outcomes[index][repeat] = (
                            0.0 if int(winner) < 0 else 1.0 if int(winner) == leaves[index].player else -1.0
                        )
    return outcomes


def collect_mcts_leaf_value_positions(
    model: PolicyValueBeliefNet,
    opponent: PolicyValueBeliefNet,
    training: TrainingConfig,
    mcts: MCTSConfig,
    positions: Sequence[_Source],
    *,
    num_envs: int,
    num_threads: int | None,
    visible_action_history: int,
    max_pending_leaves: int,
    leaf_value_scale: float = 0.0,
    opponent_value_scale: float = 0.0,
    belief_retries: int = 4,
    positions_per_game: int = 6,
    leaves_per_root: int = 2,
    repeats: int = 2,
    rollout_temperature: float = 0.35,
    label: str = "MCTS leaf value",
) -> tuple[list[EncodedValuePosition], dict[str, Any]]:
    """Probe saved raw roots and label actual routed, nonterminal depth-one leaves."""
    if min(num_envs, positions_per_game, leaves_per_root, repeats) < 1:
        raise ValueError("leaf replay needs positive batching, sample and repeat limits")
    if not np.isfinite(rollout_temperature) or rollout_temperature < 0:
        raise ValueError("leaf replay temperature must be finite and nonnegative")
    if not (0 <= leaf_value_scale <= 1 and 0 <= opponent_value_scale <= 1):
        raise ValueError("leaf replay value scales must be between zero and one")
    if positions:
        from PolyEnv import SelfPlayPool
        if not hasattr(SelfPlayPool, "submit_actor_beliefs"):
            raise RuntimeError("leaf value replay requires the actor-only PolyEnv integration patch")
    effective_repeats = repeats if rollout_temperature > 1e-5 else 1
    examples: list[EncodedValuePosition] = []
    counts: Counter[str] = Counter()
    game_counts: Counter[tuple[int, int]] = Counter()
    seen_sources: set[tuple[int, int, int]] = set()
    for start in tqdm(range(0, len(positions), num_envs), desc=f"{label} probes", unit="batch"):
        chunk = []
        for example, position, prefix in positions[start:start + num_envs]:
            key = (position.seed, position.player, position.prefix_length)
            if key in seen_sources or game_counts[key[:2]] >= positions_per_game:
                continue
            if not 0 <= position.prefix_length <= len(prefix):
                raise ValueError("a saved raw leaf source must contain the full action prefix")
            seen_sources.add(key)
            chunk.append((example, replace(position, game=len(chunk)), prefix))
        if not chunk:
            continue
        roots = [row[1] for row in chunk]
        search = _diagnostic_search(
            model, opponent, training, mcts, roots, num_threads=num_threads,
            max_pending_leaves=max_pending_leaves, visible_action_history=visible_action_history,
            belief_retries=belief_retries, model_b_search_top_actions=None, model_b_search_random_actions=None,
        )
        search.leaf_value_scale = leaf_value_scale
        search.opponent_leaf_value_scale = opponent_value_scale
        request = _replay_positions(search, roots, {position.game: prefix for _, position, prefix in chunk})
        observed: list[list[_ObservedLeaf]] = [[] for _ in chunk]
        particle = np.full(len(chunk), -1, dtype=np.int32)
        root_waves = np.zeros(len(chunk), dtype=np.int32)
        worlds: list[np.ndarray] = []

        def capture(batch, rows, encoded, unused_prediction, unused_backup, is_root):
            wave = search.counters.leaf_waves
            for local, row in enumerate(rows):
                env = int(batch["env_id"][row])
                if is_root:
                    particle[env] += 1
                    root_waves[env] = wave
                elif particle[env] >= 0 and wave == root_waves[env] + 1 and batch["agent_id"][row] == 0:
                    observed[env].append(_ObservedLeaf(
                        int(particle[env]), _slice_rows(batch, np.array([row])),
                        encoded[local].float().detach().cpu().numpy().copy(),
                    ))

        search.leaf_observer = capture
        counts["probed_roots"] += len(roots)
        try:
            _evaluation_search_with_recovery(
                search, request, np.ones(len(roots), dtype=bool), on_submitted_beliefs=worlds.append,
            )
        except BeliefRecoveryRequired:
            counts["rejected_roots"] += len(roots)
            continue
        finally:
            search.leaf_observer = None

        matched: list[_DetachedLeaf] = []
        counts["observed_leaves"] += sum(len(rows) for rows in observed)
        for row, (example, position, prefix) in enumerate(chunk):
            key = (position.seed, position.player)
            limit = min(leaves_per_root, positions_per_game - game_counts[key])
            if not observed[row]:
                counts["roots_without_candidate_leaves"] += 1
                continue
            if limit <= 0:
                continue
            source = _scalar_root(training, position, prefix)
            recovered = _resolve_leaves(
                source, position, example, _slice_rows(request, np.array([row])), observed[row],
                worlds[0][row], visible_action_history, training, limit, counts,
            )
            game_counts[key] += len(recovered)
            if not recovered:
                counts["roots_without_exact_match"] += 1
            matched.extend(recovered)
        counts["matched_leaves"] += len(matched)
        counts["matched_leaf_score_copy"] += sum(leaf.copy_after_action for leaf in matched)
        outcomes = _finish_rollouts(
            matched, (model, opponent), training, visible_action_history, effective_repeats,
            rollout_temperature, num_envs,
        )
        for leaf, returns in zip(matched, outcomes, strict=True):
            terminal = [score for score in returns if score is not None]
            counts["terminal_rollouts"] += len(terminal)
            counts["leaf_side_wins"] += terminal.count(1.0)
            counts["leaf_side_draws"] += terminal.count(0.0)
            counts["leaf_side_losses"] += terminal.count(-1.0)
            counts["truncated_rollouts"] += len(returns) - len(terminal)
            if len(terminal) != effective_repeats:
                counts["incomplete_leaves"] += 1
                continue
            position = leaf.position
            examples.append(EncodedValuePosition(
                leaf.features, leaf.turn, float(np.mean(terminal)),
                (position.seed, position.player, position.prefix_length, leaf.action, leaf.particle),
                leaf.phase, 1 if position.player == leaf.player else -1,
            ))
    return examples, {
        "valid": bool(examples), "source_roots": len(positions),
        "probed_roots": counts["probed_roots"], "rejected_roots": counts["rejected_roots"],
        "roots_without_candidate_leaves": counts["roots_without_candidate_leaves"],
        "roots_without_exact_match": counts["roots_without_exact_match"],
        "observed_leaves": counts["observed_leaves"], "matched_leaves": counts["matched_leaves"],
        "matched_leaf_score_copy": counts["matched_leaf_score_copy"],
        "unmatched_leaves": counts["unmatched_leaves"], "ambiguous_leaves": counts["ambiguous_leaves"],
        "duplicate_leaves": counts["duplicate_leaves"], "incomplete_leaves": counts["incomplete_leaves"],
        "terminal_rollouts": counts["terminal_rollouts"], "truncated_rollouts": counts["truncated_rollouts"],
        "leaf_side_wins": counts["leaf_side_wins"], "leaf_side_draws": counts["leaf_side_draws"],
        "leaf_side_losses": counts["leaf_side_losses"],
        "requested_repeats": repeats, "repeats_per_leaf": effective_repeats, "max_leaf_depth": 1,
        "positions": len(examples), "labelled_maps": len({row.game_key[0] for row in examples}),
        "phases": {phase: sum(row.phase == phase for row in examples) for phase in VALUE_PHASES},
        "target": "terminal_return_from_hypothetical_leaf_perspective",
    }
