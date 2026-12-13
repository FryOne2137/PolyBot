"""Compare plans for an entire turn in detached, actor-visible hypotheses."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from hashlib import blake2b
from math import isfinite
from typing import Any, Callable

import numpy as np
import torch

from ..data.polyenv_features import (
    action_features,
    belief_world_events,
    bounded_visible_events,
    global_features_from_obs,
    strategic_action_bias,
)
from ..training.belief_recovery import belief_generator, particle_temperature, random_stream_seed
from ..training.mcts_exploration import sample_action_weights
from .belief_mcts import _public_city_constraint
from .turn_reply import TurnReplySearch, _outcome, _step_world


@dataclass(frozen=True)
class TurnPlanConfig:
    candidates: int = 4
    max_actions: int = 32
    confirm_particles: int = 2
    min_gain: float = 0.05
    temperature: float = 0.7
    turn_interval: int = 3
    value_scale: float = 0.25
    tactical_only: bool = True
    third_turn_max_actions: int = 0
    third_turn_value_gap: float = 0.15

    def __post_init__(self):
        if self.candidates < 2 or self.max_actions < 1 or self.turn_interval < 1:
            raise ValueError("turn planning requires at least two candidates and a positive action budget and interval")
        if self.confirm_particles < 0:
            raise ValueError("turn plan confirmation particles must be nonnegative")
        if not isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("turn plan temperature must be finite and positive")
        if not 0 <= self.min_gain <= 2 or not 0 <= self.value_scale <= 1:
            raise ValueError("turn plan gain must be in [0, 2] and value scale in [0, 1]")
        if self.third_turn_max_actions < 0 or not 0 <= self.third_turn_value_gap <= 2:
            raise ValueError("third-turn action budget must be nonnegative and value gap must be in [0, 2]")


@dataclass(frozen=True)
class TurnPlanLeaf:
    world: Any
    features: np.ndarray | None
    terminal: float | None
    source_events: dict[str, np.ndarray]
    make_world: Callable[[], Any]
    actions_taken: int = 0


@dataclass(frozen=True)
class TurnPlanPair:
    raw: TurnPlanLeaf
    alternative: TurnPlanLeaf
    player: int
    turn: int
    followup: TurnPlanPair | None = None


PlanScores = tuple[float | None, float | None]


def _plan_gain(scores: PlanScores | None) -> float | None:
    if scores is None:
        return None
    raw, alternative = scores
    return None if raw is None or alternative is None else alternative - raw


@dataclass(frozen=True)
class TurnPlanHorizon:
    hypothesis_id: str
    two_turn_scores: PlanScores
    third_turn_scores: PlanScores | None
    third_turn_shadow: bool = False

    @property
    def two_turn_gain(self) -> float | None:
        return _plan_gain(self.two_turn_scores)

    @property
    def third_turn_gain(self) -> float | None:
        return _plan_gain(self.third_turn_scores)


@dataclass(frozen=True)
class TurnPlanDiagnostic:
    """Rejected plan and its score history, with paired leaves from the first hypothesis."""

    kind: str
    reason: str
    pair: TurnPlanPair
    hypotheses: tuple[TurnPlanHorizon, ...]
    raw_actions: tuple[int, ...]
    alternative_actions: tuple[int, ...]
    min_gain: float
    value_scale: float
    seed: int


@dataclass(frozen=True)
class TurnPlanDecision:
    actions: tuple[int, ...] = ()
    observations: tuple[bytes, ...] = ()
    pair: TurnPlanPair | None = None
    metrics: dict[str, int] = field(default_factory=dict)
    reason: str = "raw"
    diagnostic: TurnPlanDiagnostic | None = None


def public_signature(packet: dict) -> bytes:
    """Identify the public state a committed action was planned against."""
    digest = blake2b(digest_size=16)
    # Runtime identifiers can differ when a hypothetical state is rebuilt.
    # Legal action IDs and semantic action/board features still must agree.
    tokens = np.array(packet["map_tokens"], dtype=np.int32, copy=True)
    tokens[:, (6, 15, 22)] = 0
    categorical, continuous = action_features(packet["actions"])
    categorical[:, (3, 4)] = 0
    for array in (
        tokens,
        global_features_from_obs(packet["obs"]),
        np.asarray(packet["actions"]["action_id"], dtype=np.int64),
        categorical,
        continuous,
    ):
        digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
        digest.update(array.tobytes())
    return digest.digest()


def _tactical_rows(packet: dict) -> np.ndarray:
    actions = packet["actions"]
    action_type = np.asarray(actions["type_id"])
    tile = np.asarray(actions.get("tile_action", np.full_like(action_type, -1)))
    return (action_type == 1) | ((action_type == 8) & (tile == 14))


@dataclass(frozen=True)
class _Proposal:
    first_action: int
    sample_seed: int | None = None
    replay_actions: tuple[int, ...] = ()
    replay_observations: tuple[bytes, ...] = ()


@dataclass
class _Branch:
    world: Any
    proposal: _Proposal
    actions: list[int] = field(default_factory=list)
    observations: list[bytes] = field(default_factory=list)
    trace: list[int] = field(default_factory=list)
    reply_started: bool = False
    replay_interrupted: bool = False
    terminal: float | None = None
    score: float | None = None
    features: np.ndarray | None = None


class TurnPlanSearch(TurnReplySearch):
    """Screen full turns, then compare the finalist and raw on further particles."""

    def __init__(
        self, model, opponent, device, config: TurnPlanConfig, *,
        visible_action_history: int, belief_retries: int = 4, belief_temperature: float = 0.15,
    ):
        if belief_retries < 0 or not isfinite(belief_temperature) or belief_temperature < 0:
            raise ValueError("invalid turn plan belief budget or temperature")
        super().__init__(
            model, opponent, device, candidates=config.candidates, particles=1 + config.confirm_particles,
            visible_action_history=visible_action_history, max_rollout_actions=config.max_actions,
            belief_retries=belief_retries, belief_temperature=belief_temperature,
        )
        self.config = config

    def should_search(self, packet: dict) -> bool:
        if len(packet["actions"]["action_id"]) <= 1:
            return False
        if not self.config.tactical_only or _tactical_rows(packet).any():
            return True
        player = int(packet["obs"]["current_player"])
        tokens = np.asarray(packet["map_tokens"])
        visible = tokens[:, 0] == 1
        units = tokens[:, 4] >= 0
        cities = tokens[:, 14] == 2
        own = np.flatnonzero(visible & ((units & (tokens[:, 3] == player)) | (cities & (tokens[:, 16] == player))))
        enemy = np.flatnonzero(visible & ((units & (tokens[:, 3] >= 0) & (tokens[:, 3] != player))
                                          | (cities & (tokens[:, 16] >= 0) & (tokens[:, 16] != player))))
        if not own.size or not enemy.size:
            return False
        width = int(packet.get("spec", {}).get("map_width", round(len(tokens) ** 0.5)))
        dx = np.abs(own[:, None] % width - enemy[None, :] % width)
        dy = np.abs(own[:, None] // width - enemy[None, :] // width)
        return bool(np.any((dx <= 2) & (dy <= 2)))

    @staticmethod
    def _world(env, tokens, player, action_ids):
        try:
            world = env.make_belief_env(tokens, perspective=player)
        except (ValueError, RuntimeError):
            return None
        if world.is_done() or world.current_player() != player:
            return None
        return world if np.array_equal(world.legal_action_ids_fast(), action_ids) else None

    def _hypotheses(self, env, packet, tensors, logits, player, seed, metrics):
        """Lazily sample distinct legal hypotheses, allocating retries per particle."""
        _, city_count = _public_city_constraint(packet)
        constraints = dict(
            perspective_players=torch.tensor([player], device=self.device),
            known_city_counts=None if city_count is None else torch.tensor([city_count], device=self.device),
            action_categorical=tensors.action_categorical,
            action_mask=tensors.action_mask,
        )
        action_ids = packet["actions"]["action_id"]
        seen = set()
        for particle in range(self.particles):
            for attempt in range(self.belief_retries + 1):
                generator = belief_generator(self.device, seed, 0x504C414E, particle, attempt)
                draw = self.model.sample_completed_map_batch_from_belief_logits(
                    tensors.map_tokens, logits, temperature=particle_temperature(self.belief_temperature, attempt, particle),
                    generators=[generator], **constraints,
                )
                tokens = np.ascontiguousarray(draw[0].cpu().numpy(), dtype=np.int32)
                key = tokens.tobytes()
                if key in seen:
                    metrics["duplicate_particles"] += 1
                    continue
                initial = self._world(env, tokens, player, action_ids)
                if initial is None:
                    metrics["rejected_particles"] += 1
                    continue
                seen.add(key)
                metrics["accepted_particles"] += 1
                yield tokens, initial
                break
            else:
                # Only a single conservative hypothesis is available as a
                # final screen fallback. It must not count as extra evidence.
                if not seen:
                    draw = self.model.conservative_completed_map_batch(
                        tensors.map_tokens, suppress_unlisted_bridges=True, **constraints,
                    )
                    tokens = np.ascontiguousarray(draw[0].cpu().numpy(), dtype=np.int32)
                    initial = self._world(env, tokens, player, action_ids)
                    if initial is not None:
                        metrics["accepted_particles"] += 1
                        metrics["conservative_particles"] += 1
                        yield tokens, initial
                return

    @staticmethod
    def _sample(logits, temperature, seed):
        weights = np.exp(logits.astype(np.float64) - np.max(logits))
        return sample_action_weights(weights, temperature, np.random.default_rng(seed))

    def _proposals(self, packet, logits, raw_action, seed):
        action_ids = np.asarray(packet["actions"]["action_id"])
        proposals = [_Proposal(raw_action)]
        explored = action_ids == raw_action
        for index in range(1, self.config.candidates):
            plan_seed = random_stream_seed(seed, index)
            if index == self.config.candidates - 1:
                bias = strategic_action_bias(packet)
                tactical = _tactical_rows(packet) & (action_ids != raw_action)
                if not tactical.any():
                    # The tactical screen can also fire when an enemy is just
                    # outside attack range. Admit a purposeful visible move.
                    categorical, _ = action_features(packet["actions"])
                    targets = categorical[:, 2].clip(0, len(packet["map_tokens"]) - 1)
                    targeted = (categorical[:, 0] == 0) & (categorical[:, 2] >= 0)
                    tactical = targeted & (np.asarray(packet["map_tokens"])[targets, 0] == 1)
                    tactical &= (bias > 0) & (action_ids != raw_action)
                if tactical.any():
                    action = int(action_ids[np.argmax(np.where(tactical, bias, -np.inf))])
                    proposals.append(_Proposal(action))
                    continue
            # One lane deliberately keeps the raw first action and samples
            # later decisions, so it can improve the rest of the same turn.
            if index == 1 and self.config.candidates > 2:
                action = raw_action
            else:
                mask = explored if not explored.all() else action_ids == raw_action
                masked = np.where(mask, -np.inf, logits)
                action = int(action_ids[self._sample(masked, self.config.temperature, plan_seed)])
                explored |= action_ids == action
            proposals.append(_Proposal(action, plan_seed))
        return proposals

    def _select_action(self, branch, packet, logits, signature, own):
        legal_ids = packet["actions"]["action_id"]
        proposal = branch.proposal
        if own and proposal.replay_actions and not branch.replay_interrupted:
            index = len(branch.actions)
            if (index < len(proposal.replay_actions) and signature == proposal.replay_observations[index]
                    and proposal.replay_actions[index] in legal_ids):
                return proposal.replay_actions[index]
            branch.replay_interrupted = True
        if own and proposal.sample_seed is not None:
            seed = random_stream_seed(proposal.sample_seed, len(branch.actions))
            return int(legal_ids[self._sample(logits, self.config.temperature, seed)])
        return int(legal_ids[np.argmax(logits)])

    @staticmethod
    def _step(branch, action, player, signature, metrics):
        if signature is not None:
            branch.actions.append(action)
            branch.observations.append(signature)
        branch.trace.append(action)
        winner = _step_world(branch.world, action)
        metrics["simulated_actions"] += 1
        if winner is not None:
            branch.terminal = branch.score = _outcome(winner, player)

    def _play_step(self, branches, rows, model, player, source_events, own, metrics):
        need_inference = []
        for row in rows:
            branch = branches[row]
            legal = branch.world.legal_action_ids_fast()
            if len(legal) == 1:
                signature = public_signature(branch.world.model_request_numpy()) if own else None
                self._step(branch, int(legal[0]), player, signature, metrics)
            else:
                need_inference.append(branch)
        if not need_inference:
            return
        worlds = [branch.world for branch in need_inference]
        events = [belief_world_events(world, source_events, player, self.visible_action_history) for world in worlds]
        packets, _, output = self._forward(model, worlds, events=events)
        logits = output.policy_logits.float().cpu().numpy()
        metrics["inference_rows"] += len(worlds)
        for branch, packet, row_logits in zip(need_inference, packets, logits, strict=True):
            signature = public_signature(packet) if own else None
            action = self._select_action(branch, packet, row_logits[:len(packet["actions"]["action_id"])], signature, own)
            self._step(branch, action, player, signature, metrics)

    def _rollout(self, env, tokens, initial, packet, proposals, player, source_events, metrics, *, capture_features=False):
        legal = packet["actions"]["action_id"]
        branches = [_Branch(initial, proposals[0])]
        for proposal in proposals[1:]:
            world = self._world(env, tokens, player, legal)
            if world is None:
                raise RuntimeError("an accepted turn-plan hypothesis could not be rebuilt")
            branches.append(_Branch(world, proposal))
        signature = public_signature(packet)
        for branch in branches:
            self._step(branch, branch.proposal.first_action, player, signature, metrics)
        for _ in range(1, self.config.max_actions):
            own, reply = [], []
            for index, branch in enumerate(branches):
                if branch.terminal is not None:
                    continue
                if branch.world.current_player() != player:
                    branch.reply_started = True
                    reply.append(index)
                elif not branch.reply_started:
                    own.append(index)
            if not (own or reply):
                break
            self._play_step(branches, own, self.model, player, source_events, True, metrics)
            self._play_step(branches, reply, self.opponent, player, source_events, False, metrics)
        ready = [
            branch for branch in branches if branch.terminal is None
            and branch.reply_started and branch.world.current_player() == player
        ]
        if ready and (self.config.value_scale or capture_features):
            worlds = [branch.world for branch in ready]
            events = [belief_world_events(world, source_events, player, self.visible_action_history) for world in worlds]
            _, _, output = self._forward(self.model, worlds, events=events)
            values = output.value.float().cpu().numpy()
            features = output.state.float().cpu().numpy() if capture_features else [None] * len(ready)
            metrics["inference_rows"] += len(worlds)
            for branch, value, state in zip(ready, values, features, strict=True):
                if np.isfinite(value):
                    branch.score = float(value) * self.config.value_scale
                    branch.features = state
        else:
            for branch in ready:
                branch.score = 0.0
        metrics["complete_branches"] += sum(branch.score is not None for branch in branches)
        metrics["unfinished_branches"] += sum(branch.score is None for branch in branches)
        return branches

    def _pair(self, env, packet, player, source_events, tokens, raw, alternative):
        # A frozen source is used solely to rebuild checked detached worlds.
        # Cloning the detached result directly can lose the public score anchor.
        source = env.clone()
        legal = packet["actions"]["action_id"]

        def leaf(branch):
            trace = tuple(branch.trace)

            def make_world():
                world = self._world(source, tokens, player, legal)
                if world is None:
                    raise RuntimeError("a saved turn-plan hypothesis could not be replayed")
                for action in trace:
                    _step_world(world, action)
                return world

            return TurnPlanLeaf(branch.world, branch.features, branch.terminal, source_events, make_world, len(trace))

        return TurnPlanPair(leaf(raw), leaf(alternative), player, int(packet["obs"].get("turn", 0)))

    def _third_turn_scores(self, raw, alternative, player, source_events, metrics, *, max_actions,
                           pair=None, capture_followup=False):
        branches = raw, alternative
        active = [index for index, branch in enumerate(branches) if branch.terminal is None]
        if not active:
            return None, None
        worlds = [branch.world for branch in branches]
        if pair is not None:
            # Captured training leaves must remain at the end of the reply.
            for index in active:
                leaf = (pair.raw, pair.alternative)[index]
                worlds[index] = leaf.make_world()
                metrics["third_turn_replay_actions"] += leaf.actions_taken
        root_players = np.full(2, player)
        events = [source_events, source_events]
        first_actions = np.full(2, -1, dtype=np.int32)
        first_actions[active], inference_rows = self._continuation_actions(worlds, active, False, events, root_players)
        result = self.score_followup_turns(
            worlds, root_players, events, first_actions,
            np.asarray([raw.score, alternative.score]), max_actions=max_actions,
            value_scale=self.config.value_scale,
            capture_leaves=capture_followup and pair is not None and len(active) == 2,
        )
        metrics["third_turn_attempts"] += 1
        metrics["third_turn_simulated_actions"] += result.simulated_actions
        metrics["simulated_actions"] += result.simulated_actions
        metrics["inference_rows"] += inference_rows + result.inference_rows
        complete = np.isfinite(result.scores).all()
        if complete:
            metrics["third_turn_complete_pairs"] += 1
        else:
            metrics["third_turn_incomplete_pairs"] += 1
        followup = None
        leaves = result.followup_leaves
        if complete and leaves is not None and all(leaf is not None for leaf in leaves):
            def at_handoff(world, before, leaf):
                def make_world():
                    rebuilt = before.make_world()
                    for action in leaf.actions:
                        _step_world(rebuilt, action)
                    return rebuilt

                return TurnPlanLeaf(
                    world, leaf.features, None, before.source_events, make_world,
                    before.actions_taken + len(leaf.actions),
                )

            followup = TurnPlanPair(
                at_handoff(worlds[0], pair.raw, leaves[0]), at_handoff(worlds[1], pair.alternative, leaves[1]),
                player, pair.turn,
            )
        raw_score, alternative_score = result.scores[0]
        return (
            float(raw_score) if np.isfinite(raw_score) else None,
            float(alternative_score) if np.isfinite(alternative_score) else None,
        ), followup

    @torch.inference_mode()
    def decide(self, env, *, raw_action: int, seed: int, capture_pair: bool = False,
               diagnostic_margin: float | None = None, diagnostic_third_turn_max_actions: int = 0) -> TurnPlanDecision:
        metrics = dict.fromkeys((
            "simulated_actions", "inference_rows", "duplicate_particles", "rejected_particles",
            "accepted_particles", "conservative_particles", "complete_branches",
            "unfinished_branches", "compared_particles",
        ), 0)
        if self.config.third_turn_max_actions:
            metrics.update(dict.fromkeys((
                "third_turn_attempts", "third_turn_complete_pairs", "third_turn_incomplete_pairs",
                "third_turn_replay_actions", "third_turn_simulated_actions", "third_turn_decisions_changed",
            ), 0))
        packet = env.model_request_numpy()
        if not self.should_search(packet):
            return TurnPlanDecision(metrics=metrics, reason="quiet")
        if raw_action not in packet["actions"]["action_id"]:
            raise ValueError("turn planning requires a legal raw action")
        player = int(env.current_player())
        source_events = bounded_visible_events(env, self.visible_action_history)
        packets, tensors, output = self._forward(self.model, [env], include_belief=True, events=[source_events])
        packet = packets[0]
        metrics["inference_rows"] += 1
        hypotheses = self._hypotheses(env, packet, tensors, output.belief_logits, player, seed, metrics)
        first = next(hypotheses, None)
        if first is None:
            return TurnPlanDecision(metrics=metrics, reason="belief_unavailable")
        tokens, world = first
        proposals = self._proposals(packet, output.policy_logits[0].float().cpu().numpy(), raw_action, seed)
        raw, *others = self._rollout(
            env, tokens, world, packet, proposals, player, source_events, metrics, capture_features=capture_pair,
        )
        candidates = [branch for branch in others if branch.score is not None and branch.actions != raw.actions]
        if raw.score is None or not candidates:
            return TurnPlanDecision(metrics=metrics, reason="no_comparable_plan")
        finalist = max(candidates, key=lambda branch: branch.score)
        metrics["compared_particles"] += 1
        min_gain = self.config.min_gain
        gain = finalist.score - raw.score
        run_third = self.config.third_turn_max_actions and abs(gain) <= self.config.third_turn_value_gap
        below_threshold = diagnostic_margin is not None and max(0.0, min_gain - diagnostic_margin) <= gain <= min_gain
        capture_diagnostic = below_threshold or (diagnostic_margin is not None and run_third and gain > min_gain)
        saved = None
        if capture_pair or capture_diagnostic:
            saved = self._pair(env, packet, player, source_events, tokens, raw, finalist)
        pair = saved if capture_pair else None
        third_scores = None
        if run_third:
            third_scores, followup = self._third_turn_scores(
                raw, finalist, player, source_events, metrics, max_actions=self.config.third_turn_max_actions,
                pair=saved, capture_followup=capture_pair,
            )
            if followup is not None:
                saved = pair = replace(pair, followup=followup)
        third_gain = _plan_gain(third_scores)
        confirmations = []

        def horizon(particle_tokens, baseline, alternative, scores, *, shadow=False):
            hypothesis_id = blake2b(particle_tokens.tobytes(), digest_size=8).hexdigest()
            return TurnPlanHorizon(hypothesis_id, (baseline.score, alternative.score), scores, shadow)

        def reject(reason, *, third_turn_veto=False):
            diagnostic = None
            if saved is not None and (third_turn_veto or below_threshold):
                shadow = bool(not run_third and diagnostic_third_turn_max_actions)
                initial_scores = third_scores
                if shadow:
                    initial_scores, _ = self._third_turn_scores(
                        raw, finalist, player, source_events, Counter(), max_actions=diagnostic_third_turn_max_actions,
                        pair=saved,
                    )
                diagnostic = TurnPlanDiagnostic(
                    kind="third_turn_veto" if third_turn_veto else "below_threshold",
                    reason=reason, pair=saved,
                    hypotheses=(horizon(tokens, raw, finalist, initial_scores, shadow=shadow), *confirmations),
                    raw_actions=tuple(raw.actions), alternative_actions=tuple(finalist.actions),
                    min_gain=min_gain, value_scale=self.config.value_scale, seed=seed,
                )
            return TurnPlanDecision(pair=pair, metrics=metrics, reason=reason, diagnostic=diagnostic)

        base_possible = gain > self.config.min_gain
        third_possible = third_gain is not None and third_gain > self.config.min_gain
        if not (base_possible or third_possible):
            return reject("raw_preferred")

        actions, observations = tuple(finalist.actions), tuple(finalist.observations)
        replay = _Proposal(actions[0], replay_actions=actions, replay_observations=observations)
        confirmed_gain = confirmed_third_gain = 0.0
        for _ in range(self.config.confirm_particles):
            confirm = next(hypotheses, None)
            if confirm is None:
                return reject("belief_confirmation_unavailable")
            confirmed_raw, confirmed_alt = self._rollout(
                env, *confirm, packet, [proposals[0], replay], player, source_events, metrics,
            )
            if confirmed_raw.score is None or confirmed_alt.score is None:
                if capture_diagnostic:
                    confirmations.append(horizon(confirm[0], confirmed_raw, confirmed_alt, None))
                return reject("confirmation_incomplete")
            metrics["compared_particles"] += 1
            gain = confirmed_alt.score - confirmed_raw.score
            base_possible &= gain >= 0
            confirmed_gain += gain
            confirmed_scores = None
            if third_possible:
                confirmed_scores, _ = self._third_turn_scores(
                    confirmed_raw, confirmed_alt, player, source_events, metrics,
                    max_actions=self.config.third_turn_max_actions,
                )
                gain = _plan_gain(confirmed_scores)
                if gain is None:
                    # Keep one horizon for the entire confirmation. A timeout
                    # in either branch restores the paired two-turn result.
                    third_gain = None
                    third_possible = False
                else:
                    third_possible &= gain >= 0
                    confirmed_third_gain += gain
            if capture_diagnostic:
                confirmations.append(horizon(confirm[0], confirmed_raw, confirmed_alt, confirmed_scores))
            if not (base_possible or third_possible):
                return reject("confirmation_rejected")
        # A tie in one world is compatible with improvement. Require the
        # additional worlds alone to clear the margin, excluding the world
        # on which the best of several candidates was selected.
        if self.config.confirm_particles:
            margin = self.config.min_gain * self.config.confirm_particles
            base_possible &= confirmed_gain > margin
            third_possible &= confirmed_third_gain > margin
        selected = base_possible
        if third_gain is not None:
            selected = third_possible
            metrics["third_turn_decisions_changed"] += int(selected != base_possible)
        if not selected:
            return reject("confirmation_rejected", third_turn_veto=capture_diagnostic and base_possible and third_gain is not None)
        return TurnPlanDecision(actions, observations, pair, metrics, "plan_selected")
