"""Learn from native MCTS comparisons and matched terminal continuations."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np
import torch

from ..data.polyenv_features import (
    belief_world_events, bounded_visible_events, event_action_history, global_features_from_obs,
    native_global_features, packets_to_tensors,
)
from ..evaluation.turn_reply import PublicGameMirrors
from ..planning.turn_plan import TurnPlanLeaf
from ..planning.turn_reply import _outcome
from .belief_recovery import random_stream_seed
from .flat_experiments import isolated_rng
from .mcts_value_replay import _map_seeds
from .replay_buffer import TrainingExample
from .routed_self_play_pool import evaluate_matches_pool
from .self_play_pool_train import _root_examples
from .turn_plan_policy import TurnPlanPolicyTarget, encode_policy_target
from .turn_plan_value import _rollout_values


@dataclass(frozen=True)
class _Pair:
    # Map, scheduled game, acting seat and number of actions already played.
    key: tuple[int, int, int, int]
    raw_action: int
    search_action: int
    target: TurnPlanPolicyTarget
    hypotheses: tuple[tuple[TurnPlanLeaf, TurnPlanLeaf], ...]


def _play_plan(source, tokens, player, actions, legal):
    world = source.make_belief_env(tokens, perspective=player)
    if world.is_done() or not np.array_equal(world.legal_action_ids_fast(), legal):
        raise ValueError("detached MCTS root has a different legal action list")
    for index, action in enumerate(actions):
        valid, done, _, winner, _ = world.step_fast(action)
        if not valid:
            raise ValueError("detached MCTS plan rejected a recorded action")
        if done:
            if index != len(actions) - 1:
                raise ValueError("detached MCTS plan continues past a terminal state")
            return world, _outcome(winner, player)
    return world, None


def _branch(source, tokens, player, action, legal, journal, *, trace=None):
    actions = (action,) if trace is None else tuple(trace)
    if not actions or actions[0] != action:
        raise ValueError("detached MCTS plan does not begin with its root action")

    def replay():
        return _play_plan(source, tokens, player, actions, legal)

    world, terminal = replay()

    def make_world():
        return replay()[0]

    return TurnPlanLeaf(world, None, terminal, journal, make_world, actions_taken=len(actions))


class _PairCollector(PublicGameMirrors):
    def __init__(self, candidate, training, seeds, history, settings, game_offset, *, require_all_hypotheses=False):
        super().__init__(training, seeds, history)
        self.candidate = candidate
        self.settings = settings
        self.game_offset = game_offset
        self.require_all_hypotheses = require_all_hypotheses
        self.samples: list[dict[int, _Pair]] = [{} for _ in seeds]
        self.action_prefixes: list[list[int]] = [[] for _ in seeds]
        self.seen = Counter()
        self.rngs = [np.random.default_rng(random_stream_seed(training.seed, int(seed), game_offset + row))
                     for row, seed in enumerate(seeds)]
        self.counts = Counter()

    @property
    def pairs(self):
        return sorted((pair for sample in self.samples for pair in sample.values()), key=lambda pair: pair.key)

    def advance(self, indices, _request, actions):
        playing = actions >= 0
        global_actions = np.full(len(self.seeds), -1, dtype=np.int32)
        active = np.zeros(len(self.seeds), dtype=bool)
        global_actions[indices[playing]] = actions[playing]
        active[indices[playing]] = True
        for index in indices[playing]:
            self.action_prefixes[index].append(int(global_actions[index]))
        self._advance_mirrors(global_actions, active)

    def capture(self, context, request, row, raw_action, search_action, completed_maps, *, plan_traces=None):
        self.counts["search_disagreements"] += 1
        index, player = int(context["game_index"]), int(context["seat"])
        self.seen[index] += 1
        count = self.seen[index]
        capacity = self.settings.positions_per_game
        # A reservoir can revisit the sample after the opening, while later
        # candidates only require reconstruction with probability K / count.
        slot = count - 1 if count <= capacity else int(self.rngs[index].integers(count))
        if slot >= capacity:
            self.counts["reservoir_skipped"] += 1
            return
        self.counts["capture_attempts"] += 1
        source = self._source(index)
        if source is None or int(source.current_player()) != player:
            self.counts["mirror_mismatches"] += 1
            return
        legal = request["action_id"][row, request["action_mask"][row].astype(bool)]
        packet = source.model_request_numpy()
        native_row = {name: values[row:row + 1] for name, values in request.items()}
        globals_ = native_global_features(native_row, self.training.map_size, self.training.map_type)[0]
        if not (
            np.array_equal(packet["map_tokens"], request["map_tokens"][row])
            and np.array_equal(packet["actions"]["action_id"], legal)
            and np.array_equal(global_features_from_obs(packet["obs"]), globals_)
        ):
            self.counts["mirror_mismatches"] += 1
            return
        if raw_action == search_action or raw_action not in legal or search_action not in legal:
            raise RuntimeError("MCTS policy pair requires two different public legal actions")

        # Freeze the source before the real game advances. It is only used to
        # build actor-scoped hypotheses; decisions and labels use detached games.
        frozen = source.clone()
        journal = bounded_visible_events(source, self.history)
        actions = (raw_action, search_action)
        if getattr(self.settings, "completed_plan_targets", False):
            if (plan_traces is None or len(plan_traces) != len(completed_maps)
                    or any(len(traces) != len(actions) for traces in plan_traces)):
                self.counts["unavailable_plan_traces"] += 1
                return
            remaining = self.training.max_moves - int(context["move"])
            if any(len(trace) > remaining for traces in plan_traces for trace in traces):
                self.counts["plans_past_move_limit"] += 1
                return
        else:
            plan_traces = None
        hypotheses, seen = [], set()
        for index_in_batch, tokens in enumerate(completed_maps):
            tokens = np.array(tokens, dtype=np.int32, order="C", copy=True)
            identity = tokens.tobytes()
            if identity in seen:
                self.counts["duplicate_hypotheses"] += 1
                continue
            seen.add(identity)
            try:
                if plan_traces is None:
                    hypothesis = tuple(_branch(frozen, tokens, player, action, legal, journal) for action in actions)
                else:
                    hypothesis = tuple(
                        _branch(frozen, tokens, player, action, legal, journal, trace=trace)
                        for action, trace in zip(actions, plan_traces[index_in_batch], strict=True)
                    )
            except ValueError:
                self.counts["rejected_hypotheses"] += 1
                continue
            hypotheses.append(hypothesis)
            if len(hypotheses) == self.settings.hypotheses:
                break
        if not hypotheses or (self.require_all_hypotheses and len(hypotheses) != self.settings.hypotheses):
            self.counts["unavailable_pairs"] += 1
            return
        # Encode on the live public packet, independent of which particle won.
        comparison = {"comparison_action_id": raw_action} if self.require_all_hypotheses else {}
        target = encode_policy_target(self.candidate, self.training, request, row, search_action, **comparison)
        key = (int(context["map_seed"]), self.game_offset + index, player, int(context["move"]))
        self.counts["reservoir_replacements"] += int(slot in self.samples[index])
        self.samples[index][slot] = _Pair(key, int(raw_action), int(search_action), target, tuple(hypotheses))


class _AuxiliaryCollector:
    """Keep a bounded sample of played observations from both observers."""

    def __init__(self, training, seeds, capacity, game_offset):
        self.training = training
        self.capacity = capacity
        self.seeds = tuple(map(int, seeds))
        fraction = training.engine_action_constraint_replay_fraction if training.engine_action_constraint_weight > 0 else 0
        self.focus_capacity = max(1, round(capacity * fraction)) if fraction > 0 else 0
        self.samples: list[dict[int, TrainingExample]] = [{} for _ in seeds]
        self.focused: list[dict[int, TrainingExample]] = [{} for _ in seeds]
        self.failures: dict[int, TrainingExample] = {}
        self.observed = Counter()
        self.games = {}
        self.rngs = [
            np.random.default_rng(random_stream_seed(training.seed, int(seed), game_offset + row, 0x415558))
            for row, seed in enumerate(seeds)
        ]

    def capture(self, indices, request, active, read_targets):
        constraint_tiles = request.get("engine_action_constraint_tiles")
        constraint_scores = request.get("engine_action_constraint_scores")
        failures = request.get("engine_action_constraint_failed")
        selected = []
        for row in np.flatnonzero(active):
            index = int(indices[row])
            constrained = constraint_tiles is not None and bool(constraint_tiles[row].any())
            if failures is not None and failures[row]:
                if constrained:
                    selected.append((int(row), index, self.failures, index))
                continue
            focused = constrained and self.focus_capacity > 0
            capacity = self.focus_capacity if focused else self.capacity
            reservoir = self.focused[index] if focused else self.samples[index]
            key = (index, focused)
            self.observed[key] += 1
            seen = self.observed[key]
            slot = seen - 1 if seen <= capacity else int(self.rngs[index].integers(seen))
            if slot < capacity:
                selected.append((int(row), index, reservoir, slot))
        if not selected:
            return
        rows = [row for row, _, _, _ in selected]
        public = {field: values[rows] for field, values in request.items()}
        full_maps = read_targets()[rows]
        # These examples supervise only the auxiliary heads. The policy
        # trainer receives its separate targets from verified search moves.
        neutral = {"policy": np.zeros_like(public["action_mask"], dtype=np.float32)}
        examples = _root_examples(
            public, neutral, self.training, full_maps,
            engine_action_constraint_tiles=None if constraint_tiles is None else constraint_tiles[rows],
            engine_action_constraint_scores=None if constraint_scores is None else constraint_scores[rows],
        )
        for (_, index, reservoir, slot), example in zip(selected, examples, strict=True):
            example.map_seed = self.seeds[index]
            example.policy_loss_weight = example.value_loss_weight = 0.0
            reservoir[slot] = example

    def finish_game(self, game):
        self.games[int(game["game_index"])] = game

    def retained_examples(self, evaluated):
        # A failed search is still a valid supervised belief position from a
        # training map, even though its pair contributes no game outcome.
        examples = list(self.failures.values())
        for index, game in sorted(self.games.items()):
            seed = int(game["map_seed"])
            if seed not in evaluated:
                continue
            terminal = not bool(game["truncated"])
            focused = list(self.focused[index].values())
            regular = list(self.samples[index].values())[:self.capacity - len(focused)]
            for example in (*focused, *regular):
                example.value_loss_weight = float(terminal)
                if terminal:
                    example.value_target = _outcome(int(game["winner_player"]), example.player_id)
                examples.append(example)
        return examples


def _auxiliary_counts(examples):
    return {
        "positions": len(examples),
        "terminal_positions": sum(row.value_loss_weight > 0 for row in examples),
        "belief_positions": sum(bool(row.hidden_mask.any()) for row in examples),
        "engine_action_constraint_positions": sum(row.engine_action_constraint_priority for row in examples),
    }


def _preference_label(pair, gains_by_hypothesis, wins, losses, repeats, *, minimum_vote_margin=1):
    # Give each world equal weight even if more continuations reach the end
    # in one world. Opposite preferences across worlds veto the label.
    by_world = np.asarray([np.mean(group) for group in gains_by_hypothesis])
    if (by_world > 0).any() and (by_world < 0).any():
        return None, "conflicting_hypotheses"
    gain = float(by_world.mean())
    vote_margin = wins - losses
    if max(wins, losses) < 2 or abs(vote_margin) < minimum_vote_margin or gain * vote_margin <= 0:
        return None, "branch_advantage_unconfirmed"
    # Keep the direction as a hard label. Confidence stays separate so a
    # noisy win never teaches the policy to raise the losing move's score.
    return replace(
        pair.target, preference=float(gain > 0),
        preference_weight=(abs(gain) / 2.0) * abs(vote_margin) / (len(gains_by_hypothesis) * repeats),
    ), ("search_advantage_confirmed" if gain > 0 else "raw_advantage_confirmed")


def _paired_results(
    pairs, outcomes, repeats, minimum_paired_repeats, *, learn_preferences=False,
    repeat_budgets=None, minimum_per_hypothesis=1, minimum_vote_margin=1,
):
    examples, report = [], []
    for pair in pairs:
        pair_repeats = repeats if repeat_budgets is None else repeat_budgets.get(pair.key, repeats)
        gains_by_hypothesis, outcomes_by_hypothesis = [], []
        for particle in range(len(pair.hypotheses)):
            key = (*pair.key, particle)
            scores = [
                [outcomes.get((key, branch, repeat)) for branch in range(2)]
                for repeat in range(pair_repeats)
            ]
            gains = [search - raw for raw, search in scores if raw is not None and search is not None]
            gains_by_hypothesis.append(gains)
            outcomes_by_hypothesis.append(scores)
        gains = [gain for group in gains_by_hypothesis for gain in group]
        wins = sum(gain > 0 for gain in gains)
        losses = sum(gain < 0 for gain in gains)
        target = None
        if (len(gains) < minimum_paired_repeats
                or any(len(group) < minimum_per_hypothesis for group in gains_by_hypothesis)):
            reason = "insufficient_complete_rollouts"
        elif learn_preferences:
            target, reason = _preference_label(
                pair, gains_by_hypothesis, wins, losses, pair_repeats,
                minimum_vote_margin=minimum_vote_margin,
            )
        elif wins < 2 or wins <= losses or sum(gains) <= 0 or any(sum(group) < 0 for group in gains_by_hypothesis):
            reason = "search_advantage_unconfirmed"
        else:
            reason = "search_advantage_confirmed"
            target = pair.target
        if target is not None:
            examples.append(target)
        report.append({
            "map_seed": pair.key[0], "game_index": pair.key[1], "seat": pair.key[2], "move": pair.key[3],
            "raw_action_id": pair.raw_action, "mcts_action_id": pair.search_action,
            "terminal_scores_by_hypothesis": outcomes_by_hypothesis,
            "planned_repeats_per_hypothesis": pair_repeats,
            "completed_repeats_by_hypothesis": [len(group) for group in gains_by_hypothesis],
            "completed_repeats": len(gains), "mcts_better_repeats": wins, "raw_better_repeats": losses,
            "mean_wdl_gain": float(np.mean(gains)) if gains else None, "reason": reason,
            **({"preference": target.preference, "preference_weight": target.preference_weight}
               if learn_preferences and target is not None else {}),
        })
    return examples, report


def _continuation_jobs(pairs, outcomes, first_repeat, stop_repeat):
    jobs = []
    for pair in pairs:
        for particle, branches in enumerate(pair.hypotheses):
            # Each world has independent streams. Both moves in a world use
            # the same repeat's seed, including across extension batches.
            key = (*pair.key, particle)
            for repeat in range(first_repeat, stop_repeat):
                for branch, leaf in enumerate(branches):
                    if leaf.terminal is None:
                        jobs.append((key, branch, repeat, leaf))
                    else:
                        outcomes[key, branch, repeat] = leaf.terminal
    return jobs


def _extension_pairs(pairs, initial_labels, repeats, tie_fraction, seed):
    """Spend extra repeats on evidence in either direction and a sample of ties."""
    extended, counts = [], Counter()
    for pair, row in zip(pairs, initial_labels, strict=True):
        if row["completed_repeats"] < len(pair.hypotheses) * repeats:
            category = "incomplete"
        elif row["mcts_better_repeats"] or row["raw_better_repeats"]:
            category = "informative"
        else:
            stream = random_stream_seed(seed, *pair.key, 0x455854)
            if np.random.default_rng(stream).random() >= tie_fraction:
                continue
            category = "tied"
        extended.append(pair)
        counts[category] += 1
    return extended, counts


@torch.no_grad()
def _attach_plan_values(candidate, pairs, labels, examples, history, batch_size):
    """Supervise the same value inputs used to compare completed plans."""
    worlds, journals, groups = [], [], []
    admitted = (pair_and_label for pair_and_label in zip(pairs, labels, strict=True)
                if "preference" in pair_and_label[1])
    for pair_index, (pair, row) in enumerate(admitted):
        player = pair.key[2]
        for branches, repeats in zip(pair.hypotheses, row["terminal_scores_by_hypothesis"], strict=True):
            if any(leaf.terminal is not None for leaf in branches):
                continue
            complete = [scores for scores in repeats if all(score is not None for score in scores)]
            if not complete:
                continue
            observers = [int(leaf.world.current_player()) for leaf in branches]
            if observers[0] != observers[1]:
                raise RuntimeError("paired plan value requires the same leaf observer")
            sign = 1.0 if observers[0] == player else -1.0
            groups.append((pair_index, sign * np.mean(complete, axis=0)))
            for leaf in branches:
                worlds.append(leaf.world)
                journals.append(belief_world_events(leaf.world, leaf.source_events, player, history))
    if not groups:
        return examples

    device = next(candidate.parameters()).device
    states = []
    for start in range(0, len(worlds), batch_size):
        stop = start + batch_size
        events = journals[start:stop]
        packets = [world.model_request_numpy() for world in worlds[start:stop]]
        tensors = packets_to_tensors(packets, device, events)
        histories, masks = zip(*(event_action_history(events_, history) for events_ in events), strict=True)
        output = candidate(
            tensors.map_tokens, tensors.global_features, tensors.action_categorical,
            tensors.action_continuous, tensors.action_mask, tensors.event_features,
            action_history=torch.as_tensor(np.stack(histories), dtype=torch.float32, device=device),
            action_history_mask=torch.as_tensor(np.stack(masks), dtype=torch.bool, device=device),
            include_belief=False,
        )
        states.append(output.state.float().cpu())
    paired_states = torch.cat(states).reshape(len(groups), 2, -1)
    by_example = {}
    for (index, targets), features in zip(groups, paired_states, strict=True):
        if torch.isfinite(features).all():
            by_example.setdefault(index, []).append((features, targets))
    for index, world_values in by_example.items():
        features, targets = zip(*world_values, strict=True)
        examples[index] = replace(
            examples[index], value_features=torch.stack(features),
            value_targets=torch.as_tensor(np.stack(targets), dtype=torch.float32),
        )
    return examples


def collect_mcts_policy_pairs(
    candidate, opponent, training, mcts, maps, *, settings, pool_options,
    auxiliary_out: list[TrainingExample] | None = None, auxiliary_positions_per_game: int = 12,
):
    """Label disagreements on fresh training maps with both seats represented.

    Each continuation uses the same accepted world and random stream per seat
    for raw and search. Only complete paired outcomes from the acting seat's
    perspective can support a policy target.

    An auxiliary sink additionally receives live observations with real
    win/draw/loss labels and training-only hidden map targets.
    """
    collection_started = perf_counter()
    maps = tuple(maps)
    if not maps or len(_map_seeds(maps)) != len(maps) or len(training.player_tribes) != 2:
        raise ValueError("MCTS policy collection requires distinct paired maps and two players")
    if (settings.positions_per_game < 1 or settings.hypotheses < 1 or settings.rollout_repeats < 1
            or settings.rollout_max_actions < 1 or not np.isfinite(settings.rollout_temperature)
            or settings.rollout_temperature <= 0 or not 2 <= settings.minimum_paired_repeats
            <= settings.hypotheses * settings.rollout_repeats):
        raise ValueError("invalid MCTS policy rollout budget")
    seeds = [int(seed) for seed in maps for _ in range(2)]
    options = dict(pool_options)
    three_turn = options.get("verified_turn_reply") is not None
    completed_plans = getattr(settings, "completed_plan_targets", False)
    if three_turn and settings.hypotheses != 2:
        raise ValueError("verified three-turn policy labels require both search hypotheses")
    if completed_plans and not three_turn:
        raise ValueError("completed policy plan targets require verified turn search")
    max_repeats = getattr(settings, "rollout_max_repeats", None)
    if max_repeats is None:
        max_repeats = settings.rollout_repeats
    tie_fraction = getattr(settings, "rollout_tie_extension_fraction", 0.25)
    if max_repeats < settings.rollout_repeats or not 0 <= tie_fraction <= 1:
        raise ValueError("invalid adaptive rollout budget")
    adaptive = max_repeats > settings.rollout_repeats
    if adaptive and not three_turn:
        raise ValueError("adaptive policy rollouts require verified three-turn search")
    num_envs = options.pop("num_envs", 8)
    num_envs = int(options.setdefault("max_envs", num_envs))
    rollout_batch_size = getattr(settings, "rollout_batch_size", None)
    if rollout_batch_size is not None and rollout_batch_size < 1:
        raise ValueError("terminal rollout batch size must be positive")
    history = int(options.get("visible_action_history", 0))
    if num_envs < 2 or history < 0:
        raise ValueError("MCTS policy collection requires at least two slots and nonnegative history")
    if auxiliary_out is not None and auxiliary_positions_per_game < 1:
        raise ValueError("MCTS auxiliary collection requires a positive per-game capacity")
    if auxiliary_out is not None and not 0 <= training.engine_action_constraint_replay_fraction <= 1:
        raise ValueError("engine action constraint replay fraction must be between zero and one")
    options.update(
        replace_failed_pairs=False, skip_failed_fixed_pairs=True,
        model_a_uses_mcts=True, model_b_uses_mcts=False,
        model_a_label="policy teacher", model_b_label="raw opponent", game_callback=None, decision_callback=None,
        turn_reply=None,
        turn_plan=None, plan_pair_callback=None, plan_move_callback=None, plan_diagnostic_callback=None,
    )
    if completed_plans:
        options["capture_verified_plan_traces"] = True
    pairs, chunks, counts = [], [], Counter()
    auxiliary_rows = []
    chunk_size = num_envs - num_envs % 2
    rollout_options = dict(
        seed=training.seed, history=history, temperature=settings.rollout_temperature,
        max_actions=settings.rollout_max_actions,
        batch_size=rollout_batch_size if rollout_batch_size is not None else num_envs,
        match_max_moves=training.max_moves, refill=rollout_batch_size is not None,
    )
    extended, extension_counts = [], Counter()
    modes = candidate.training, opponent.training
    try:
        candidate.eval()
        opponent.eval()
        with isolated_rng(), torch.no_grad():
            for start in range(0, len(seeds), chunk_size):
                schedule = seeds[start:start + chunk_size]
                collector = _PairCollector(
                    candidate, training, schedule, history, settings, start,
                    require_all_hypotheses=three_turn,
                )
                options.update(map_seeds=schedule, action_callback=collector.advance)
                if three_turn:
                    options["belief_comparison_callback"] = collector.capture
                else:
                    options["belief_decision_callback"] = collector.capture
                auxiliary = None
                if auxiliary_out is not None:
                    auxiliary = _AuxiliaryCollector(training, schedule, auxiliary_positions_per_game, start)
                    options.update(game_callback=auxiliary.finish_game, training_position_callback=auxiliary.capture)
                arena = evaluate_matches_pool(candidate, opponent, training, mcts, len(schedule), **options)
                completed = int(arena.get("completed_games", 0))
                valid = bool(arena.get("valid")) and completed == len(schedule)
                captured = collector.pairs
                partial = bool(arena.get("partial_evaluation"))
                evaluated = set()
                if valid:
                    evaluated.update(schedule)
                    retained = captured
                elif partial:
                    evaluated.update(arena.get("evaluated_map_seeds", ()))
                    retained = [pair for pair in captured if pair.key[0] in evaluated]
                else:
                    retained = []
                skipped = []
                for event in arena.get("evaluation_skipped_pair_events", ()):
                    # Preserve the actual played action prefix for diagnosing
                    # a later failure without the original network weights.
                    prefixes = [collector.action_prefixes[index] for index in event["game_indices"]]
                    skipped.append({**event, "action_prefixes": prefixes})
                chunks.append({
                    "valid": valid, "map_seeds": schedule[::2], "planned_games": len(schedule),
                    "partial_evaluation": partial,
                    "completed_games": completed, "truncated_games": arena.get("truncated_games"),
                    "invalid_reason": None if valid else arena.get("invalid_reason", "incomplete collection"),
                    "belief_failure_details": arena.get("belief_failure_details"),
                    "skipped_pair_events": skipped,
                    "belief_movement_repair_trials": int(arena.get("belief_movement_repair_trials", 0)),
                    "belief_movement_repaired_roots": int(arena.get("belief_movement_repaired_roots", 0)),
                    "captured_pairs": len(captured), "retained_pairs": len(retained),
                    **{name: value for name, value in arena.items() if name.startswith("three_turn_")},
                })
                if auxiliary is not None:
                    rows = auxiliary.retained_examples(evaluated)
                    chunks[-1]["auxiliary"] = _auxiliary_counts(rows)
                    auxiliary_rows.extend(rows)
                counts.update(collector.counts)
                pairs.extend(retained)
                counts["discarded_pairs"] += len(captured) - len(retained)
            outcomes = {}
            jobs = _continuation_jobs(pairs, outcomes, 0, settings.rollout_repeats)
            simulated = len(jobs)
            started = perf_counter()
            if jobs:
                outcomes.update(_rollout_values(
                    (candidate, opponent), jobs, description="label MCTS policy disagreements", **rollout_options,
                ))
            initial_examples, initial_labels = _paired_results(
                pairs, outcomes, settings.rollout_repeats, settings.minimum_paired_repeats,
                learn_preferences=three_turn,
            )
            if adaptive:
                # The extension takes the full additional budget in both
                # worlds, regardless of which move was initially preferred.
                extended, extension_counts = _extension_pairs(
                    pairs, initial_labels, settings.rollout_repeats, tie_fraction, training.seed,
                )
                jobs = _continuation_jobs(extended, outcomes, settings.rollout_repeats, max_repeats)
                simulated += len(jobs)
                if jobs:
                    outcomes.update(_rollout_values(
                        (candidate, opponent), jobs, description="confirm MCTS policy disagreements",
                        **rollout_options,
                    ))
            rollout_seconds = perf_counter() - started
            if adaptive:
                examples, labels = _paired_results(
                    pairs, outcomes, settings.rollout_repeats, settings.minimum_paired_repeats,
                    learn_preferences=True, repeat_budgets={pair.key: max_repeats for pair in extended},
                    minimum_per_hypothesis=settings.rollout_repeats, minimum_vote_margin=2,
                )
            else:
                examples, labels = initial_examples, initial_labels
            if completed_plans and auxiliary_out is not None:
                examples = _attach_plan_values(
                    candidate, pairs, labels, list(examples), history, rollout_options["batch_size"],
                )
    finally:
        candidate.train(modes[0])
        opponent.train(modes[1])

    rescued_targets = dropped_targets = reversed_targets = 0
    if adaptive:
        for initial, final in zip(initial_labels, labels, strict=True):
            before, after = initial.get("preference"), final.get("preference")
            rescued_targets += before is None and after is not None
            dropped_targets += before is not None and after is None
            reversed_targets += before is not None and after is not None and before != after
    valid = any(chunk["valid"] or (chunk["partial_evaluation"] and chunk["completed_games"] > 0) for chunk in chunks)
    mcts_preferred = sum(row["reason"] == "search_advantage_confirmed" for row in labels)
    raw_preferred = sum(row["reason"] == "raw_advantage_confirmed" for row in labels)
    elapsed = perf_counter() - collection_started
    report = {
        "valid": valid,
        "reason": (
            "collection_invalid" if not valid else "collected" if examples else
            "no_supported_preferences" if three_turn else "no_supported_search_moves"
        ),
        "map_seeds": list(map(int, maps)), "arena_chunks": chunks, "captured_pairs": len(pairs),
        "target_source": "completed_turn_plans" if completed_plans else "first_actions",
        "paired_plan_value_worlds": sum(
            len(row.value_targets) for row in examples if getattr(row, "value_targets", None) is not None
        ),
        "target_map_seeds": [row["map_seed"] for row in labels
                             if row["reason"] in ("search_advantage_confirmed", "raw_advantage_confirmed")],
        "targets": len(examples), "completed_paired_repeats": sum(row["completed_repeats"] for row in labels),
        "counts": dict(counts), "pairs": labels,
        "mcts_preferred": mcts_preferred, "raw_preferred": raw_preferred,
        "elapsed_seconds": elapsed, "verified_per_hour": 3600 * len(examples) / elapsed if elapsed > 0 else 0.0,
        "adaptive_rollouts": {
            "enabled": adaptive, "initial_repeats": settings.rollout_repeats, "max_repeats": max_repeats,
            "extended_pairs": len(extended), "informative_pairs_extended": extension_counts["informative"],
            "incomplete_pairs_extended": extension_counts["incomplete"],
            "tied_pairs_extended": extension_counts["tied"], "initial_targets": len(initial_examples),
            "verified_targets": len(examples), "rescued_targets": rescued_targets,
            "dropped_targets": dropped_targets, "reversed_targets": reversed_targets,
        },
        "terminal_rollouts": {
            "simulated": simulated, "seconds": rollout_seconds,
            "batch_size": rollout_batch_size if rollout_batch_size is not None else num_envs,
            "refill": rollout_batch_size is not None,
        },
    }
    if three_turn and examples:
        weights = [row.preference_weight for row in examples]
        report["preference_weights"] = {
            "mean": float(np.mean(weights)), "median": float(np.median(weights)),
            "min": float(min(weights)), "max": float(max(weights)),
        }
    if auxiliary_out is not None:
        auxiliary_out.extend(auxiliary_rows)
        report["auxiliary"] = _auxiliary_counts(auxiliary_rows)
    return examples, report
