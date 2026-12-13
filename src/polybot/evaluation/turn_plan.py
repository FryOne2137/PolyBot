"""Commit a simulated turn plan only while it matches the live public game."""

from collections import Counter, deque

import numpy as np

from ..data.polyenv_features import global_features_from_obs, native_global_features
from ..planning.turn_plan import TurnPlanSearch, public_signature
from ..training.belief_recovery import random_stream_seed
from .turn_reply import PublicGameMirrors


class TurnPlanArena(PublicGameMirrors):
    """Run the turn planner over actor-only mirrors of native arena games."""

    def __init__(
        self, models, device, training, seeds, config, history, *,
        belief_retries, belief_temperature, pair_callback=None, move_callback=None,
        diagnostic_callback=None, diagnostic_margin=0.025, diagnostic_third_turn_max_actions=0,
    ):
        if (config.third_turn_max_actions or diagnostic_third_turn_max_actions) and len(training.player_tribes) != 2:
            raise ValueError("third-turn value comparison requires exactly two players")
        super().__init__(training, seeds, history)
        self.config = config
        self.search = TurnPlanSearch(
            *models, device, config, visible_action_history=history,
            belief_retries=belief_retries, belief_temperature=belief_temperature,
        )
        self.pair_callback = pair_callback
        self.move_callback = move_callback
        self.diagnostic_callback = diagnostic_callback
        self.diagnostic_options = {} if diagnostic_callback is None else {
            "diagnostic_margin": diagnostic_margin,
            "diagnostic_third_turn_max_actions": diagnostic_third_turn_max_actions,
        }
        self.previous_players = np.full(len(seeds), -1, dtype=np.int32)
        self.turns = np.zeros(len(seeds), dtype=np.int32)
        self.next_attempt = np.ones(len(seeds), dtype=np.int32)
        self.replanned = np.zeros(len(seeds), dtype=bool)
        self.changed_this_turn = np.zeros(len(seeds), dtype=bool)
        self.pending = [deque() for _ in seeds]
        self.stats = Counter({
            "turn_starts": 0, "plans_attempted": 0, "plans_committed": 0, "moves_changed": 0,
            "turns_changed": 0, "observation_mismatches": 0, "mirror_mismatches": 0, "replans": 0,
        })

    def _checked_packet(self, request, row, env, legal_ids):
        if env is None or int(env.current_player()) != int(request["to_play"][row]):
            return None
        packet = env.model_request_numpy()
        if not (
            np.array_equal(packet["map_tokens"], request["map_tokens"][row])
            and np.array_equal(packet["actions"]["action_id"], legal_ids)
        ):
            return None
        native_row = {name: values[row:row + 1] for name, values in request.items()}
        native_globals = native_global_features(native_row, self.training.map_size, self.training.map_type)[0]
        return packet if np.array_equal(native_globals, global_features_from_obs(packet["obs"])) else None

    def _attempt(self, row, env, context, raw_action):
        self.stats["plans_attempted"] += 1
        decision = self.search.decide(
            env, raw_action=raw_action, capture_pair=self.pair_callback is not None,
            seed=random_stream_seed(
                self.training.seed, context["map_seed"], context["seat"], context["moves"],
            ),
            **self.diagnostic_options,
        )
        self.stats.update(decision.metrics)
        self.stats[f"decision_{decision.reason}"] += 1
        self.pending[row].extend(zip(decision.actions, decision.observations, strict=True))
        if self.pair_callback is not None and decision.pair is not None:
            self.pair_callback(context, decision.pair)
        if self.diagnostic_callback is not None and decision.diagnostic is not None:
            self.diagnostic_callback(context, decision.diagnostic)

    def refine(self, request, active, selected, indices, moves):
        """Replace an action row only after checking the matching public packet."""
        for row in np.flatnonzero(active & (request["agent_id"] == 0)):
            player = int(request["to_play"][row])
            start = player != self.previous_players[row]
            queue = self.pending[row]
            if start:
                self.turns[row] += 1
                self.stats["turn_starts"] += 1
                self.replanned[row] = self.changed_this_turn[row] = False
                queue.clear()
            eligible = start and self.turns[row] >= self.next_attempt[row]
            if not (eligible or queue):
                continue
            legal_rows = np.flatnonzero(request["action_mask"][row])
            legal_ids = request["action_id"][row, legal_rows]
            env = self._source(row)
            packet = self._checked_packet(request, row, env, legal_ids)
            if packet is None:
                self.stats["mirror_mismatches"] += 1
                queue.clear()
                continue
            signature = public_signature(packet)
            context = {
                "map_seed": int(self.seeds[row]), "game_index": int(indices[row]),
                "seat": player, "moves": int(moves[row]), "turn": int(packet["obs"]["turn"]),
            }
            raw_action = int(request["action_id"][row, selected[row]])
            replanning = False
            if queue and queue[0][1] != signature:
                queue.clear()
                self.stats["observation_mismatches"] += 1
                eligible = not self.replanned[row]
                self.replanned[row] = True
                replanning = eligible
            if eligible and self.search.should_search(packet):
                self.next_attempt[row] = self.turns[row] + self.config.turn_interval
                self._attempt(row, env, context, raw_action)
                self.stats["replans"] += int(replanning)
                self.stats["plans_committed"] += int(bool(queue) and queue[0][1] == signature)
            if not queue:
                continue
            action, expected = queue.popleft()
            matches = np.flatnonzero(legal_ids == action)
            if signature != expected or len(matches) != 1:
                queue.clear()
                self.stats["observation_mismatches"] += 1
                continue
            selected[row] = legal_rows[matches[0]]
            if action != raw_action:
                self.stats["moves_changed"] += 1
                if not self.changed_this_turn[row]:
                    self.stats["turns_changed"] += 1
                    if self.move_callback is not None:
                        self.move_callback(context, request, row, action)
                    self.changed_this_turn[row] = True

    def advance(self, request, actions, active):
        self.previous_players[active] = request["to_play"][active]
        self._advance_mirrors(actions, active)
