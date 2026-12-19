"""Score candidate first actions after a full reply in detached belief worlds."""

from dataclasses import dataclass

import numpy as np
import torch

from ..data.polyenv_features import (
    belief_world_events, event_action_history, packets_to_tensors, visible_events_or_empty,
)
from ..training.belief_recovery import particle_temperature
from .belief_mcts import _public_city_constraint


def _outcome(winner: int, player: int) -> float:
    return 0.0 if winner < 0 else (1.0 if winner == player else -1.0)


def _step_world(world, action: int) -> int | None:
    valid, done, _, winner, _ = world.step_fast(action)
    if not valid:
        raise RuntimeError(f"PolyEnv rejected legal turn-reply action {action}")
    return int(winner) if done else None


@dataclass
class TurnReplyDecision:
    action_id: int
    accepted_particles: int = 0
    comparable_particles: int = 0
    simulated_actions: int = 0
    unfinished_branches: int = 0


@dataclass(frozen=True)
class TurnReplyConfig:
    particles: int = 1
    max_rollout_actions: int = 24
    turn_interval: int = 3
    visit_gap: float = 0.25
    min_value_gain: float = 0.05
    third_turn_max_actions: int = 0
    third_turn_value_gap: float = 0.15
    third_turn_min_interval: int = 6

    def __post_init__(self):
        if self.particles < 1 or self.max_rollout_actions < 1 or self.turn_interval < 1:
            raise ValueError("turn-reply budgets and interval must be positive")
        if not 0 <= self.visit_gap <= 1:
            raise ValueError("turn-reply visit gap must be in [0, 1]")
        if not 0 <= self.min_value_gain <= 2:
            raise ValueError("turn-reply value gain must be in [0, 2]")
        if self.third_turn_max_actions < 0 or self.third_turn_min_interval < 1:
            raise ValueError("third-turn action budget must be nonnegative and its interval must be positive")
        if not 0 <= self.third_turn_value_gap <= 2:
            raise ValueError("third-turn value gap must be in [0, 2]")


@dataclass(frozen=True)
class FollowupTurnLeaf:
    features: np.ndarray
    actions: tuple[int, ...]


@dataclass
class PairedTurnResult:
    scores: np.ndarray
    simulated_actions: int
    inference_rows: int
    unfinished_branches: int
    next_actions: np.ndarray | None = None
    followup_leaves: tuple[FollowupTurnLeaf | None, ...] | None = None
    action_traces: tuple[tuple[int, ...], ...] | None = None


class TurnReplySearch:
    def __init__(
        self, model, opponent, device, *, candidates, particles, visible_action_history,
        max_rollout_actions, belief_retries, belief_temperature,
    ):
        self.model = model
        self.opponent = opponent
        self.device = device
        self.candidates = candidates
        self.particles = particles
        self.visible_action_history = visible_action_history
        self.max_rollout_actions = max_rollout_actions
        self.belief_retries = belief_retries
        self.belief_temperature = belief_temperature

    def _forward(self, model, worlds, *, include_belief=False, events=None):
        packets = [world.model_request_numpy() for world in worlds]
        if events is None:
            # Preserve the input profile of the standalone value experiments.
            for packet in packets:
                actions = packet["actions"]
                for field in ("damage_dealt", "damage_received"):
                    actions[field] = np.full_like(actions["action_id"], -1)
            tensors = packets_to_tensors(packets, self.device, include_event_summary=False)
            events = [visible_events_or_empty(world) for world in worlds]
        else:
            tensors = packets_to_tensors(packets, self.device, events)
        histories, masks = zip(*[
            event_action_history(row, self.visible_action_history) for row in events
        ], strict=True)
        output = model(
            tensors.map_tokens, tensors.global_features, tensors.action_categorical, tensors.action_continuous,
            tensors.action_mask, tensors.event_features,
            action_history=torch.as_tensor(np.stack(histories), dtype=torch.float32, device=self.device),
            action_history_mask=torch.as_tensor(np.stack(masks), dtype=torch.bool, device=self.device),
            include_belief=include_belief,
        )
        return packets, tensors, output

    @torch.inference_mode()
    def policy_actions(self, worlds, *, opponent=False, events=None, model_override=None) -> list[int]:
        model = (self.opponent if opponent else self.model) if model_override is None else model_override
        options = {} if events is None else {"events": events}
        packets, tensors, output = self._forward(model, worlds, **options)
        return self._greedy_actions(packets, tensors, output)

    @staticmethod
    def _greedy_actions(packets, tensors, output) -> list[int]:
        rows = output.policy_logits.masked_fill(~tensors.action_mask, -torch.inf).argmax(dim=1).tolist()
        return [int(packet["actions"]["action_id"][row]) for packet, row in zip(packets, rows, strict=True)]

    def _accepted_worlds(self, env, packet, tensors, logits, root_player, root_actions):
        _, city_count = _public_city_constraint(packet)
        constraints = dict(
            perspective_players=torch.tensor([root_player], device=self.device),
            known_city_counts=None if city_count is None else torch.tensor([city_count], device=self.device),
            action_categorical=tensors.action_categorical, action_mask=tensors.action_mask,
        )

        def materialize(tokens):
            try:
                world = env.make_belief_env(np.ascontiguousarray(tokens[0].cpu().numpy(), dtype=np.int32),
                                            perspective=root_player)
            except (ValueError, RuntimeError):
                return None
            if (world.is_done() or world.current_player() != root_player
                    or not np.array_equal(world.legal_action_ids_fast(), root_actions)):
                return None
            return world

        worlds = []
        for attempt in range(self.belief_retries + 1):
            for particle in range(self.particles - len(worlds)):
                tokens = self.model.sample_completed_map_batch_from_belief_logits(
                    tensors.map_tokens, logits, temperature=particle_temperature(self.belief_temperature, attempt, particle),
                    **constraints,
                )
                world = materialize(tokens)
                if world is not None:
                    worlds.append(world)
            if len(worlds) == self.particles:
                return worlds
        if not worlds:
            tokens = self.model.conservative_completed_map_batch(
                tensors.map_tokens, suppress_unlisted_bridges=True, **constraints,
            )
            world = materialize(tokens)
            if world is not None:
                worlds.append(world)
        return worlds

    def _rollout_branches(self, worlds, actions, root_player):
        # All candidates start from clones of the same hypotheses. The live
        # simulator is only used to build the detached worlds.
        branches = [world.clone() for world in worlds for _ in actions]
        scores, ready, steps, _, _ = self._rollout_batch(
            branches, np.tile(actions, len(worlds)), np.full(len(branches), root_player),
        )
        return scores.reshape(len(worlds), len(actions)), ready.reshape(len(worlds), len(actions)), branches, steps

    def _rollout_batch(self, branches, actions, root_players, *, source_events=None, opponent_models=None,
                       capture_traces=False):
        scores = np.full(len(branches), np.nan, dtype=np.float64)
        observed_reply = np.zeros(len(branches), dtype=bool)
        ready = np.zeros(len(branches), dtype=bool)
        traces = [[] for _ in branches] if capture_traces else None
        for index, (branch, action) in enumerate(zip(branches, actions, strict=True)):
            winner = _step_world(branch, int(action))
            if traces is not None:
                traces[index].append(int(action))
            if winner is not None:
                scores[index] = _outcome(winner, root_players[index])

        simulated_actions = len(branches)
        inference_rows = 0
        for depth in range(1, self.max_rollout_actions + 1):
            candidate_rows, opponent_rows = [], []
            for index in np.flatnonzero(np.isnan(scores) & ~ready):
                if branches[index].current_player() != root_players[index]:
                    observed_reply[index] = True
                    opponent_rows.append(index)
                elif observed_reply[index]:
                    ready[index] = True
                else:
                    candidate_rows.append(index)
            if depth == self.max_rollout_actions or not (candidate_rows or opponent_rows):
                break
            for rows, opponent in ((candidate_rows, False), (opponent_rows, True)):
                if not rows:
                    continue
                if source_events is None:
                    chosen = self.policy_actions([branches[index] for index in rows], opponent=opponent)
                    inference_rows += len(rows)
                else:
                    chosen, evaluated = self._continuation_actions(
                        branches, rows, opponent, source_events, root_players, opponent_models=opponent_models,
                    )
                    inference_rows += evaluated
                for index, action in zip(rows, chosen, strict=True):
                    winner = _step_world(branches[index], action)
                    if traces is not None:
                        traces[index].append(int(action))
                    if winner is not None:
                        scores[index] = _outcome(winner, root_players[index])
                simulated_actions += len(rows)
        return scores, ready, simulated_actions, inference_rows, traces

    def _continuation_actions(self, branches, rows, opponent, source_events, root_players, *, opponent_models=None):
        actions = np.empty(len(rows), dtype=np.int32)
        need_policy = []
        for offset, index in enumerate(rows):
            legal = branches[index].legal_action_ids_fast()
            if len(legal) == 1:
                actions[offset] = legal[0]
            else:
                need_policy.append(offset)
        groups = {None: need_policy} if need_policy else {}
        if opponent and opponent_models is not None:
            groups = {}
            for offset in need_policy:
                groups.setdefault(opponent_models[rows[offset]], []).append(offset)
        for model, offsets in groups.items():
            indices = [rows[offset] for offset in offsets]
            events = [self._branch_events(branches, source_events, root_players, i) for i in indices]
            options = {"model_override": model} if model is not None else {}
            actions[offsets] = self.policy_actions(
                [branches[i] for i in indices], opponent=opponent, events=events, **options,
            )
        return actions, len(need_policy)

    def _branch_events(self, branches, source_events, root_players, index):
        return belief_world_events(
            branches[index], source_events[index], root_players[index], self.visible_action_history,
        )

    @torch.inference_mode()
    def score_paired_replies(self, branches, actions, root_players, source_events, *, prepare_followup=False,
                             value_scale=1.0, opponent_models=None, capture_traces=False):
        """Score paired candidates on detached worlds at the start of their next turn."""
        scores, ready, steps, inference_rows, traces = self._rollout_batch(
            branches, actions, root_players, source_events=source_events, opponent_models=opponent_models,
            capture_traces=capture_traces,
        )
        complete = (np.isfinite(scores) | ready).reshape(-1, 2).all(axis=1)
        rows = np.flatnonzero(ready & np.repeat(complete, 2))
        next_actions = np.full(len(branches), -1, dtype=np.int32) if prepare_followup else None
        if rows.size and (value_scale or prepare_followup):
            events = [self._branch_events(branches, source_events, root_players, i) for i in rows]
            packets, tensors, output = self._forward(self.model, [branches[i] for i in rows], events=events)
            scores[rows] = value_scale * output.value.reshape(-1).float().cpu().numpy() if value_scale else 0.0
            if next_actions is not None:
                # The value forward also computed the first follow-up action.
                next_actions[rows] = self._greedy_actions(packets, tensors, output)
            inference_rows += len(rows)
        elif rows.size:
            scores[rows] = 0.0
        unfinished = int((~(np.isfinite(scores) | ready)).sum())
        return PairedTurnResult(
            scores.reshape(-1, 2), steps, inference_rows, unfinished, next_actions,
            action_traces=tuple(map(tuple, traces)) if traces is not None else None,
        )

    @torch.inference_mode()
    def score_followup_turns(self, branches, root_players, source_events, first_actions, previous_scores, *,
                             max_actions, value_scale=1.0, capture_leaves=False, capture_traces=False):
        """Play the second own turn and score the opposing observer at the handoff."""
        scores = np.where(first_actions >= 0, np.nan, previous_scores.reshape(-1))
        handed_off = np.zeros(len(branches), dtype=bool)
        traces = [[] for _ in branches] if capture_leaves or capture_traces else None
        simulated_actions = inference_rows = 0
        for depth in range(max_actions):
            rows = np.flatnonzero(np.isnan(scores) & ~handed_off)
            if not rows.size:
                break
            if depth == 0:
                chosen = first_actions[rows]
            else:
                chosen, evaluated = self._continuation_actions(branches, rows, False, source_events, root_players)
                inference_rows += evaluated
            for index, action in zip(rows, chosen, strict=True):
                winner = _step_world(branches[index], int(action))
                if traces is not None:
                    traces[index].append(int(action))
                if winner is not None:
                    scores[index] = _outcome(winner, root_players[index])
                else:
                    handed_off[index] = branches[index].current_player() != root_players[index]
            simulated_actions += len(rows)

        complete = (np.isfinite(scores) | handed_off).reshape(-1, 2).all(axis=1)
        rows = np.flatnonzero(handed_off & np.repeat(complete, 2))
        followup_leaves = [None] * len(branches) if capture_leaves else None
        if rows.size and (value_scale or capture_leaves):
            events = [self._branch_events(branches, source_events, root_players, i) for i in rows]
            _, _, output = self._forward(self.model, [branches[i] for i in rows], events=events)
            scores[rows] = -value_scale * output.value.reshape(-1).float().cpu().numpy() if value_scale else 0.0
            if followup_leaves is not None:
                features = output.state.float().cpu().numpy()
                for index, feature in zip(rows, features, strict=True):
                    if np.isfinite(feature).all():
                        followup_leaves[index] = FollowupTurnLeaf(feature, tuple(traces[index]))
            inference_rows += len(rows)
        elif rows.size:
            scores[rows] = 0.0
        unfinished = int((~(np.isfinite(scores) | handed_off)).sum())
        return PairedTurnResult(
            scores.reshape(-1, 2), simulated_actions, inference_rows, unfinished,
            followup_leaves=None if followup_leaves is None else tuple(followup_leaves),
            action_traces=tuple(map(tuple, traces)) if capture_traces else None,
        )

    def _score_branches(self, worlds, actions, root_player):
        scores, ready, branches, steps = self._rollout_branches(worlds, actions, root_player)
        if ready.any():
            _, _, output = self._forward(self.model, [branches[index] for index in np.flatnonzero(ready)])
            values = output.value.reshape(-1).tolist()
            if not np.isfinite(values).all():
                raise RuntimeError("nonfinite value after opponent reply")
            scores[ready] = values
        return scores, steps

    @torch.inference_mode()
    def decide(self, env) -> TurnReplyDecision:
        packets, tensors, output = self._forward(self.model, [env], include_belief=True)
        packet = packets[0]
        legal = packet["actions"]["action_id"]
        logits = output.policy_logits[0, :len(legal)].float().cpu().numpy()
        actions = legal[np.argsort(-logits, kind="stable")[:self.candidates]]
        fallback = int(actions[0])
        if len(actions) == 1:
            return TurnReplyDecision(fallback)

        root_player = env.current_player()
        worlds = self._accepted_worlds(env, packet, tensors, output.belief_logits, root_player, legal)
        if not worlds:
            return TurnReplyDecision(fallback)
        scores, steps = self._score_branches(worlds, actions, root_player)
        # Dropping an incomplete branch for only one candidate changes the
        # sampled world distribution. Keep the whole world or drop it.
        comparable = np.isfinite(scores).all(axis=1)
        chosen = int(actions[scores[comparable].mean(axis=0).argmax()]) if comparable.any() else fallback
        return TurnReplyDecision(chosen, len(worlds), int(comparable.sum()), steps, int(np.isnan(scores).sum()))
