"""Compare turn-reply search with native MCTS on a fixed paired arena."""

from time import perf_counter

import numpy as np
from tqdm.auto import tqdm

from ..data.polyenv_features import bounded_visible_events
from ..infrastructure.device import select_device
from ..infrastructure.randomness import seed_everything
from ..planning.turn_reply import TurnReplySearch, _outcome, _step_world
from ..training.routed_self_play_pool import evaluate_matches_pool
from .matches import _new_env


class PublicGameMirrors:
    """Lazily replay the actions taken by the native arena in scalar games."""

    def __init__(self, training, seeds, history):
        self.training = training
        self.seeds = np.asarray(seeds, dtype=np.uint32).copy()
        self.history = history
        self.sources = {}
        self.prefixes = [[] for _ in seeds]

    def _source(self, row):
        if row not in self.sources:
            env = _new_env(int(self.seeds[row]), self.training, visible_action_history=self.history)
            for action in self.prefixes[row]:
                valid, done, *_ = env.step_fast(action)
                if not valid or done:
                    env = None
                    break
            self.sources[row] = env
            self.prefixes[row].clear()
        return self.sources[row]

    def _advance_mirrors(self, actions, active):
        for row in np.flatnonzero(active):
            action = int(actions[row])
            if row not in self.sources:
                self.prefixes[row].append(action)
            elif self.sources[row] is not None:
                valid, *_ = self.sources[row].step_fast(action)
                if not valid:
                    self.sources[row] = None

    def _reset_mirrors(self, rows, seeds):
        self.seeds[rows] = seeds
        for row in rows:
            self.sources.pop(row, None)
            self.prefixes[row].clear()


class MCTSTurnReply(PublicGameMirrors):
    """Refine close MCTS decisions using the hypotheses already used by the tree."""

    def __init__(self, models, device, training, seeds, config, history, *, value_scale=1.0, opponent_agents=None):
        super().__init__(training, seeds, history)
        self.config = config
        if not 0 <= value_scale <= 1:
            raise ValueError("turn-reply value scale must be in [0, 1]")
        self.value_scale = value_scale
        self.opponent_models = None
        if opponent_agents is not None:
            agents = np.asarray(opponent_agents, dtype=np.int32)
            if agents.shape != self.seeds.shape or np.any((agents < 1) | (agents >= len(models))):
                raise ValueError("turn-reply opponent routing requires a frozen model per slot")
            self.opponent_models = tuple(models[agent] for agent in agents)
        self.search = TurnReplySearch(
            models[0], models[1], device, candidates=2, particles=config.particles, visible_action_history=history,
            max_rollout_actions=config.max_rollout_actions, belief_retries=0, belief_temperature=0.0,
        )
        self.previous_players = np.full(len(seeds), -1, dtype=np.int32)
        self.turns_seen = np.zeros(len(seeds), dtype=np.int32)
        self.next_reply_turn = np.ones(len(seeds), dtype=np.int32)
        self.next_third_turn = np.ones(len(seeds), dtype=np.int32)
        self.stats = dict.fromkeys((
            "turn_starts", "close_turns", "scored_turns", "changed_moves", "unavailable_roots",
            "cooldown_turns", "paired_worlds", "unfinished_branches", "simulated_actions", "inference_rows",
            "refinement_seconds", "mirror_seconds",
        ), 0.0)
        if config.third_turn_max_actions:
            if len(training.player_tribes) != 2:
                raise ValueError("turn-reply follow-up value requires two players")
            self.stats.update(dict.fromkeys((
                "third_turn_attempts", "third_turn_scored", "third_turn_changed_moves",
                "third_turn_simulated_actions", "third_turn_inference_rows", "third_turn_unfinished_branches",
                "third_turn_seconds",
            ), 0.0))

    def advance(self, request, actions, active):
        """Keep a lazy source mirror by stepping only actions actually played."""
        self.previous_players[active] = request["to_play"][active]
        self._advance_mirrors(actions, active)

    def reset_slots(self, rows, seeds):
        """Discard mirrors and turn clocks before the slots start new games."""
        self._reset_mirrors(rows, seeds)
        self.previous_players[rows] = -1
        self.turns_seen[rows] = 0
        self.next_reply_turn[rows] = 1
        self.next_third_turn[rows] = 1

    def refine(self, request, root, active, selected, particles, *, eligible=None, action_support=None):
        players = np.asarray(request["to_play"])
        starts = active & (request["agent_id"] == 0) & (players != self.previous_players)
        self.stats["turn_starts"] += int(starts.sum())
        self.turns_seen[starts] += 1
        ready = starts & (self.turns_seen >= self.next_reply_turn)
        self.stats["cooldown_turns"] += int(starts.sum() - ready.sum())
        if particles is None:
            return
        if eligible is not None:
            ready &= eligible
        branches, actions, root_players, journals, pending = [], [], [], [], []
        opponents = []
        for row in np.flatnonzero(ready):
            chosen = int(selected[row])
            visits = root["visit_count"][row]
            candidates = root["action_mask"][row].astype(bool) & (visits > 0)
            if action_support is not None:
                candidates &= action_support[row]
            challengers = np.flatnonzero(candidates)
            challengers = challengers[challengers != chosen]
            if not len(challengers) or not candidates[chosen]:
                continue
            other = int(challengers[np.argmax(visits[challengers])])
            leading_visits, alternate_visits = (int(visits[i]) for i in (chosen, other))
            gap = abs(leading_visits - alternate_visits) / (leading_visits + alternate_visits)
            if gap > self.config.visit_gap:
                continue
            self.stats["close_turns"] += 1
            self.next_reply_turn[row] = self.turns_seen[row] + self.config.turn_interval
            player = int(players[row])
            source = self._source(row)
            if (source is None or int(source.current_player()) != player
                    or not np.array_equal(source.model_request_numpy()["map_tokens"], request["map_tokens"][row])):
                self.stats["unavailable_roots"] += 1
                continue

            root_actions = root["action_id"][row, [chosen, other]].tolist()
            legal = request["action_id"][row, request["action_mask"][row].astype(bool)]
            journal = bounded_visible_events(source, self.history)
            first = len(branches) // 2
            seen = set()
            for tokens in particles[row]:
                key = tokens.tobytes()
                if key in seen:
                    continue
                seen.add(key)
                try:
                    # Build each branch from identical tokens. A scalar clone
                    # can discard the detached world's public score anchor.
                    pair = [source.make_belief_env(tokens, perspective=player) for _ in root_actions]
                except ValueError:
                    continue
                if any(world.is_done() or not np.array_equal(world.legal_action_ids_fast(), legal) for world in pair):
                    continue
                branches.extend(pair)
                actions.extend(root_actions)
                root_players.extend((player, player))
                journals.extend((journal, journal))
                if self.opponent_models is not None:
                    opponents.extend((self.opponent_models[row],) * 2)
                if len(branches) // 2 - first >= self.config.particles:
                    break
            end = len(branches) // 2
            if end > first:
                pending.append((row, other, slice(first, end)))
            else:
                self.stats["unavailable_roots"] += 1

        if not pending:
            return
        third_enabled = self.config.third_turn_max_actions > 0
        rollout_options = {"value_scale": self.value_scale} if self.value_scale != 1.0 else {}
        if opponents:
            rollout_options["opponent_models"] = opponents
        reply = self.search.score_paired_replies(
            branches, actions, root_players, journals, prepare_followup=third_enabled, **rollout_options,
        )
        self.stats["simulated_actions"] += reply.simulated_actions
        self.stats["inference_rows"] += reply.inference_rows
        self.stats["unfinished_branches"] += reply.unfinished_branches
        scored = []
        for row, other, span in pending:
            comparable = np.arange(span.start, span.stop)[np.isfinite(reply.scores[span]).all(axis=1)]
            self.stats["paired_worlds"] += len(comparable)
            if not len(comparable):
                continue
            self.stats["scored_turns"] += 1
            paired = reply.scores[comparable]
            scored.append((row, other, comparable, float(np.mean(paired[:, 1] - paired[:, 0]))))

        followup = self._followup_gains(scored, reply, branches, root_players, journals) if third_enabled else {}
        for row, other, _, reply_gain in scored:
            if followup.get(row, reply_gain) > self.config.min_value_gain:
                selected[row] = other
                self.stats["changed_moves"] += 1

    def _followup_gains(self, scored, reply, branches, root_players, journals):
        world_indices, pending = [], []
        for row, _, comparable, reply_gain in scored:
            if (self.turns_seen[row] < self.next_third_turn[row]
                    or abs(reply_gain) > self.config.third_turn_value_gap):
                continue
            indices = (2 * comparable[:, None] + np.arange(2)).ravel()
            if not (reply.next_actions[indices] >= 0).any():
                continue
            self.next_third_turn[row] = self.turns_seen[row] + self.config.third_turn_min_interval
            start = len(world_indices)
            world_indices.extend(comparable)
            pending.append((row, slice(start, len(world_indices)), reply_gain))

        if not pending:
            return {}
        indices = (2 * np.asarray(world_indices)[:, None] + np.arange(2)).ravel()
        self.stats["third_turn_attempts"] += len(pending)
        started = perf_counter()
        result = self.search.score_followup_turns(
            [branches[i] for i in indices], [root_players[i] for i in indices], [journals[i] for i in indices],
            reply.next_actions[indices], reply.scores[world_indices], max_actions=self.config.third_turn_max_actions,
            **({"value_scale": self.value_scale} if self.value_scale != 1.0 else {}),
        )
        self.stats["third_turn_seconds"] += perf_counter() - started
        self.stats["third_turn_simulated_actions"] += result.simulated_actions
        self.stats["third_turn_inference_rows"] += result.inference_rows
        self.stats["third_turn_unfinished_branches"] += result.unfinished_branches
        gains = {}
        for row, span, reply_gain in pending:
            paired = result.scores[span]
            # Keep the same set of worlds for the two horizons. If any branch
            # times out, restore the original two-turn decision for this root.
            if not np.isfinite(paired).all():
                continue
            self.stats["third_turn_scored"] += 1
            gain = float(np.mean(paired[:, 1] - paired[:, 0]))
            threshold = self.config.min_value_gain
            if abs(gain) <= threshold:
                continue
            self.stats["third_turn_changed_moves"] += int((gain > threshold) != (reply_gain > threshold))
            gains[row] = gain
        return gains


def _play_turn_reply_games(search, training, seeds, *, max_envs):
    records = {}
    stats = dict(turns=0, scored_turns=0, simulated_actions=0, unfinished_branches=0,
                 accepted_particles=0, comparable_particles=0)
    with tqdm(total=len(seeds), desc="evaluate turn-reply search vs raw opponent", unit="game") as progress:
        for start in range(0, len(seeds), max_envs):
            batch = seeds[start:start + max_envs]
            games = [
                _new_env(seed, training, visible_action_history=search.visible_action_history)
                for seed in batch
            ]
            sides = (start + np.arange(len(batch))) % 2
            previous_players = np.full(len(batch), -1)
            active = set(range(len(batch)))
            for _ in range(training.max_moves):
                if not active:
                    break
                actions = {}
                policy_rows = ([], [])
                for row in sorted(active):
                    player = games[row].current_player()
                    if player != sides[row]:
                        policy_rows[1].append(row)
                    elif player == previous_players[row]:
                        policy_rows[0].append(row)
                    else:
                        decision = search.decide(games[row])
                        actions[row] = decision.action_id
                        stats["turns"] += 1
                        stats["scored_turns"] += int(decision.comparable_particles > 0)
                        for name in ("simulated_actions", "unfinished_branches", "accepted_particles", "comparable_particles"):
                            stats[name] += getattr(decision, name)
                    previous_players[row] = player
                for opponent, rows in enumerate(policy_rows):
                    if rows:
                        chosen = search.policy_actions([games[row] for row in rows], opponent=bool(opponent))
                        actions.update(zip(rows, chosen, strict=True))
                for row, action in actions.items():
                    winner = _step_world(games[row], action)
                    if winner is not None:
                        records[batch[row], int(sides[row])] = (1.0 + _outcome(winner, int(sides[row]))) / 2
                        active.remove(row)
                        progress.update(1)
            progress.update(len(active))
    stats["policy_only_turns"] = stats["turns"] - stats["scored_turns"]
    return records, stats


def evaluate_turn_reply_benchmark(
    model, opponent, training, mcts, games, *,
    num_envs, num_threads, visible_action_history, max_pending_leaves,
    candidates, max_rollout_actions, belief_retries,
):
    """Keep map seeds, seat swaps, opponent and real-game limits fixed."""
    seeds = [training.seed + index // 2 for index in range(games)]
    baseline = {}
    invalid_maps = []
    batch_size = num_envs - num_envs % 2

    def run_mcts(schedule):
        def record(game):
            if not game["truncated"]:
                baseline[game["map_seed"], game["model_a_player"]] = game["score_a"]

        result = evaluate_matches_pool(
            model, opponent, training, mcts, len(schedule), model_b_uses_mcts=False,
            num_threads=num_threads, visible_action_history=visible_action_history,
            max_pending_leaves=max_pending_leaves, max_envs=num_envs, belief_retries=belief_retries,
            belief_action_mode="root_shield", leaf_value_scale=0.0, opponent_leaf_value_scale=1.0,
            map_seeds=schedule, replace_failed_pairs=False, model_a_label="baseline (0,1)",
            model_b_label="raw opponent", game_callback=record,
        )
        return bool(result["valid"])

    start_time = perf_counter()
    for start in range(0, games, batch_size):
        schedule = seeds[start:start + batch_size]
        if run_mcts(schedule):
            continue
        if len(schedule) == 2:
            invalid_maps.append(schedule[0])
        else:
            for index in range(0, len(schedule), 2):
                if not run_mcts(schedule[index:index + 2]):
                    invalid_maps.append(schedule[index])
    baseline_seconds = perf_counter() - start_time

    seed_everything(training.seed)
    model.eval()
    opponent.eval()
    search = TurnReplySearch(
        model, opponent, select_device(training.device),
        candidates=candidates, particles=mcts.particles, visible_action_history=visible_action_history,
        max_rollout_actions=max_rollout_actions, belief_retries=belief_retries, belief_temperature=0.0,
    )
    start_time = perf_counter()
    turn_reply, stats = _play_turn_reply_games(search, training, seeds, max_envs=batch_size)
    turn_reply_seconds = perf_counter() - start_time
    common_maps = [
        seed for seed in seeds[::2]
        if all((seed, side) in baseline and (seed, side) in turn_reply for side in (0, 1))
    ]
    arms = {}
    for name, records, seconds in (
        ("mcts_0_1", baseline, baseline_seconds), ("turn_reply", turn_reply, turn_reply_seconds),
    ):
        scores = [records[seed, side] for seed in common_maps for side in (0, 1)]
        arms[name] = {
            "wins": scores.count(1.0), "draws": scores.count(0.5), "losses": scores.count(0.0),
            "paired_score": float(np.mean(scores)) if scores else None,
            "completed_games": len(records), "elapsed_seconds": seconds,
        }
    arms["turn_reply"].update(stats)
    arms["turn_reply"]["truncated_games"] = games - len(turn_reply)
    arms["mcts_0_1"]["invalid_map_seeds"] = invalid_maps
    arms["mcts_0_1"]["truncated_games"] = games - 2 * len(invalid_maps) - len(baseline)
    differences = [
        sum(turn_reply[seed, side] - baseline[seed, side] for side in (0, 1)) / 2
        for seed in common_maps
    ]
    return {
        "valid": bool(common_maps), "baseline_simulations": mcts.simulations,
        "turn_candidates": candidates, "turn_max_rollout_actions": max_rollout_actions,
        "planned_games_per_arm": games, "scheduled_map_seeds": seeds[::2],
        "compared_games_per_arm": 2 * len(common_maps), "compared_map_seeds": common_maps,
        "arms": arms, "paired_score_delta": float(np.mean(differences)) if differences else None,
    }
