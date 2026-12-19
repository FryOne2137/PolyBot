"""Verify a native MCTS proposal with matched turn continuations."""

from dataclasses import asdict, dataclass

import numpy as np

from ..data.polyenv_features import bounded_visible_events, global_features_from_obs, native_global_features
from ..planning.turn_reply import TurnReplySearch
from .turn_reply import PublicGameMirrors


_HYPOTHESES = 2
_CANDIDATES = 2
_BRANCHES = _HYPOTHESES * _CANDIDATES


@dataclass(frozen=True)
class VerifiedTurnReplyConfig:
    max_reply_actions: int = 64
    max_next_turn_actions: int = 32
    min_gain: float = 0.05
    require_particle_agreement: bool = False

    def __post_init__(self):
        if self.max_reply_actions < 1 or self.max_next_turn_actions < 0:
            raise ValueError("verified-policy requires a positive reply budget and a nonnegative follow-up budget")
        if not 0 <= self.min_gain <= 2:
            raise ValueError("verified-policy turn value gain must be in [0, 2]")

    def replay_options(self):
        options = asdict(self)
        if not self.require_particle_agreement:
            # Keep the existing replay identity when the legacy decision rule is used.
            options.pop("require_particle_agreement")
        return options


class VerifiedTurnReply(PublicGameMirrors):
    """Compare the public raw move and the native proposal in the same worlds."""

    def __init__(self, models, device, training, seeds, config, visible_action_history, *, value_scale,
                 capture_plan_traces=False):
        if len(training.player_tribes) != 2 or len(models) != 2:
            raise ValueError("verified-policy three-turn planning requires two players and models")
        if not 0 <= value_scale <= 1:
            raise ValueError("verified-policy turn value scale must be in [0, 1]")
        super().__init__(training, seeds, visible_action_history)
        self.config = config
        self.value_scale = value_scale
        self.capture_plan_traces = capture_plan_traces
        self.search = TurnReplySearch(
            models[0], models[1], device, candidates=_CANDIDATES, particles=_HYPOTHESES,
            visible_action_history=visible_action_history, max_rollout_actions=config.max_reply_actions,
            belief_retries=0, belief_temperature=0.0,
        )
        self.previous_players = np.full(len(seeds), -1, dtype=np.int32)
        self.comparison_columns = np.full(len(seeds), -1, dtype=np.int32)
        self.comparison_traces: dict[int, tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]] = {}
        self.stats = dict.fromkeys((
            "turn_starts", "attempted_roots", "scored_roots", "changed_moves", "unavailable_roots",
            "insufficient_particles", "incomplete_reply_roots", "incomplete_next_turn_roots",
            "simulated_actions", "inference_rows", "particle_disagreement_roots",
        ), 0)
        self.stats.update(refinement_seconds=0.0, mirror_seconds=0.0)

    def search_mask(self, request, active):
        """Use native search at model A turn boundaries with a choice to make."""
        return (
            active & (request["agent_id"] == 0) & (request["to_play"] != self.previous_players)
            & (np.count_nonzero(request["action_mask"], axis=1) > 1)
        )

    def advance(self, request, actions, active):
        self.previous_players[active] = request["to_play"][active]
        self._advance_mirrors(actions, active)

    def _checked_source(self, request, row, player, legal_ids):
        source = self._source(row)
        if source is None or int(source.current_player()) != player:
            return None
        packet = source.model_request_numpy()
        if (
            not np.array_equal(packet["map_tokens"], request["map_tokens"][row])
            or not np.array_equal(packet["actions"]["action_id"], legal_ids)
        ):
            return None
        native_row = {name: values[row:row + 1] for name, values in request.items()}
        native_globals = native_global_features(native_row, self.training.map_size, self.training.map_type)[0]
        return source if np.array_equal(native_globals, global_features_from_obs(packet["obs"])) else None

    @staticmethod
    def _shared_branches(source, particles, player, legal_ids):
        branches, seen = [], set()
        for tokens in particles:
            key = tokens.tobytes()
            if key in seen:
                continue
            seen.add(key)
            try:
                standalones = [source.make_belief_env(tokens, perspective=player) for _ in range(_CANDIDATES)]
            except ValueError:
                continue
            if any(
                world.is_done() or int(world.current_player()) != player
                or not np.array_equal(world.legal_action_ids_fast(), legal_ids)
                for world in standalones
            ):
                continue
            branches.extend(standalones)
            if len(branches) == _BRANCHES:
                return branches
        return []

    def refine(self, request, root, active, selected, particles, raw_policy):
        """Select a challenger and expose all completed comparisons for labeling."""
        self.comparison_columns.fill(-1)
        self.comparison_traces.clear()
        ready = self.search_mask(request, active)
        self.stats["turn_starts"] += int(ready.sum())
        verified = np.zeros(len(selected), dtype=bool)
        branches, actions, players, journals, pending = [], [], [], [], []
        for row in np.flatnonzero(ready):
            public_columns = np.flatnonzero(request["action_mask"][row])
            legal_ids = request["action_id"][row, public_columns]
            raw_id = int(legal_ids[raw_policy[row, public_columns].argmax()])
            root_ids = root["action_id"][row]
            raw_columns = np.flatnonzero(root["action_mask"][row] & (root_ids == raw_id))
            if len(raw_columns) != 1:
                raise RuntimeError("verified-policy search root does not preserve the public raw move")
            raw_column = int(raw_columns[0])
            proposal = int(selected[row])
            selected[row] = raw_column
            visits = root["visit_count"][row]
            if proposal == raw_column:
                runners_up = np.flatnonzero(
                    root["action_mask"][row] & np.isin(root_ids, legal_ids) & (root_ids != raw_id) & (visits > 0),
                )
                if not len(runners_up):
                    continue
                proposal = int(runners_up[visits[runners_up].argmax()])
            if particles is None or visits[proposal] <= 0 or root_ids[proposal] not in legal_ids:
                self.stats["unavailable_roots"] += 1
                continue
            self.stats["attempted_roots"] += 1
            player = int(request["to_play"][row])
            source = self._checked_source(request, row, player, legal_ids)
            if source is None:
                self.stats["unavailable_roots"] += 1
                continue
            shared = self._shared_branches(source, particles[row], player, legal_ids)
            if not shared:
                self.stats["insufficient_particles"] += 1
                continue
            branches.extend(shared)
            actions.extend([raw_id, int(root_ids[proposal])] * _HYPOTHESES)
            players.extend([player] * _BRANCHES)
            journals.extend([bounded_visible_events(source, self.history)] * _BRANCHES)
            pending.append((row, proposal))
        if not pending:
            return verified

        use_followup = self.config.max_next_turn_actions > 0
        trace_option = {"capture_traces": True} if self.capture_plan_traces else {}
        reply = self.search.score_paired_replies(
            branches, actions, players, journals, prepare_followup=use_followup,
            value_scale=0.0 if use_followup else self.value_scale, **trace_option,
        )
        self.stats["simulated_actions"] += reply.simulated_actions
        self.stats["inference_rows"] += reply.inference_rows
        reply_scores = reply.scores.reshape(-1, _HYPOTHESES, _CANDIDATES)
        complete_replies = np.flatnonzero(np.isfinite(reply_scores).all(axis=(1, 2)))
        self.stats["incomplete_reply_roots"] += len(pending) - len(complete_replies)
        if not len(complete_replies):
            return verified

        scored = reply_scores[complete_replies]
        followup_traces = None
        if use_followup:
            indexes = (complete_replies[:, None] * _BRANCHES + np.arange(_BRANCHES)).ravel()
            next_turn = self.search.score_followup_turns(
                [branches[i] for i in indexes], [players[i] for i in indexes], [journals[i] for i in indexes],
                reply.next_actions[indexes], scored.reshape(-1, _CANDIDATES),
                max_actions=self.config.max_next_turn_actions, value_scale=self.value_scale, **trace_option,
            )
            self.stats["simulated_actions"] += next_turn.simulated_actions
            self.stats["inference_rows"] += next_turn.inference_rows
            scored = next_turn.scores.reshape(-1, _HYPOTHESES, _CANDIDATES)
            followup_traces = next_turn.action_traces
        for offset, (i, scores) in enumerate(zip(complete_replies, scored, strict=True)):
            if not np.isfinite(scores).all():
                self.stats["incomplete_next_turn_roots"] += 1
                continue
            self.stats["scored_roots"] += 1
            row, proposal = pending[i]
            self.comparison_columns[row] = proposal
            if self.capture_plan_traces:
                traces = reply.action_traces[i * _BRANCHES:(i + 1) * _BRANCHES]
                if followup_traces is not None:
                    suffixes = followup_traces[offset * _BRANCHES:(offset + 1) * _BRANCHES]
                    traces = tuple(prefix + suffix for prefix, suffix in zip(traces, suffixes, strict=True))
                self.comparison_traces[row] = ((traces[0], traces[1]), (traces[2], traces[3]))
            gains = scores[:, 1] - scores[:, 0]
            if gains.mean() > self.config.min_gain:
                if self.config.require_particle_agreement and (gains < 0).any():
                    self.stats["particle_disagreement_roots"] += 1
                    continue
                selected[row] = proposal
                verified[row] = True
                self.stats["changed_moves"] += 1
        return verified
