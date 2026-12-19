from types import SimpleNamespace

import numpy as np
import pytest
import torch

from polybot.config import TrainingConfig
from polybot.evaluation import turn_reply as evaluation
from polybot.planning.turn_reply import PairedTurnResult, TurnReplyConfig, TurnReplySearch


LEGAL_ACTIONS = np.array([104, 201, 309], dtype=np.int32)


class DetachedWorld:
    def __init__(self, scripts=None, *, multiple_actions=False):
        self.scripts = scripts
        self.multiple_actions = multiple_actions
        self.actions = []

    def is_done(self):
        return False

    def current_player(self):
        return self.players[len(self.actions)] if self.actions else 1

    def legal_action_ids_fast(self):
        if not self.actions:
            return LEGAL_ACTIONS
        action = self.followups[len(self.actions) - 1]
        return np.array([action, action + 100] if self.multiple_actions else [action], dtype=np.int32)

    def step_fast(self, action):
        if not self.actions:
            self.players, self.followups, self.winner = self.scripts[action]
        else:
            assert action == self.followups[len(self.actions) - 1]
        self.actions.append(action)
        done = self.winner is not None and len(self.actions) == len(self.players) - 1
        return True, done, 0.0, self.winner if done else -1, None

    def visible_events_numpy(self, since):
        base = 100 if self.current_player() == 1 else 200
        return {"type_id": np.arange(base + 1, base + len(self.actions) + 1, dtype=np.int32)[since:]}


class SourceWorld:
    def __init__(self, tokens, scripts=None):
        self.tokens = tokens
        self.scripts = scripts
        self.submissions = []
        self.played = []

    def current_player(self):
        return 1

    def model_request_numpy(self):
        return {"map_tokens": self.tokens}

    def visible_events_numpy(self, since):
        return {"type_id": np.array([901], dtype=np.int32)[since:]}

    def make_belief_env(self, tokens, *, perspective):
        detached = DetachedWorld(self.scripts)
        self.submissions.append((tokens.copy(), perspective, detached))
        return detached

    def step_fast(self, action):
        self.played.append(action)
        return True, False, 0.0, -1, None


def make_root(visits=((6, 1, 7, 100),)):
    rows = len(visits)
    request = {
        "to_play": np.ones(rows, dtype=np.int32),
        "agent_id": np.zeros(rows, dtype=np.int32),
        "map_tokens": np.full((rows, 3, 2), -1, dtype=np.int32),
        "action_id": np.tile(np.append(LEGAL_ACTIONS, -1), (rows, 1)),
        "action_mask": np.tile(np.array([True, True, True, False]), (rows, 1)),
    }
    root = {**request, "visit_count": np.array(visits, dtype=np.int32)}
    selected = np.full(rows, 2, dtype=np.int32)
    active = np.ones(rows, dtype=bool)
    return request, root, active, selected


def make_reply(config, *, rows=1):
    return evaluation.MCTSTurnReply(
        (object(), object()), torch.device("cpu"), TrainingConfig(device="cpu"),
        list(range(1123, 1123 + rows)), config, 8,
    )


def test_refine_uses_the_same_distinct_submitted_worlds_for_both_mcts_actions(monkeypatch):
    request, root, active, selected = make_root()
    source = SourceWorld(request["map_tokens"][0])
    reply = make_reply(TurnReplyConfig(particles=2, turn_interval=1))
    monkeypatch.setattr(evaluation, "_new_env", lambda *args, **kwargs: source)
    first = np.arange(6, dtype=np.int32).reshape(3, 2)
    second = first + 12

    def score(worlds, actions, root_players, journals, *, prepare_followup=False):
        assert len({id(world) for world in worlds}) == 4
        assert worlds == [submission[2] for submission in source.submissions]
        assert actions == [309, 104, 309, 104]
        assert root_players == [1, 1, 1, 1]
        assert [row["type_id"].tolist() for row in journals] == [[901]] * 4
        assert source.played == []
        assert not prepare_followup
        return PairedTurnResult(np.array([[0.1, 0.4], [0.0, 0.2]]), 10, 4, 0)

    monkeypatch.setattr(reply.search, "score_paired_replies", score)
    reply.refine(request, root, active, selected, np.array([[first, first, second]]))

    np.testing.assert_array_equal([row[0] for row in source.submissions], [first, first, second, second])
    assert [row[1] for row in source.submissions] == [1, 1, 1, 1]
    np.testing.assert_array_equal(selected, [0])
    assert reply.stats["paired_worlds"] == 2
    assert reply.stats["changed_moves"] == 1
    reply.advance(request, root["action_id"][np.arange(len(selected)), selected], active)
    assert source.played == [104]


@pytest.mark.parametrize("timed_out_action", [104, 309])
def test_refine_keeps_mcts_choice_when_either_branch_times_out(monkeypatch, timed_out_action):
    request, root, active, selected = make_root()
    scripts = {action: ((1, 0, 0, 1), (11, 13), None) for action in (104, 309)}
    scripts[timed_out_action] = ((1, 0, 0, 0), (11, 13), None)
    source = SourceWorld(request["map_tokens"][0], scripts)
    reply = make_reply(TurnReplyConfig(max_rollout_actions=3))
    monkeypatch.setattr(evaluation, "_new_env", lambda *args, **kwargs: source)

    def no_inference(*args, **kwargs):
        pytest.fail("an incomplete pair cannot reach value inference, and continuation moves are forced")

    monkeypatch.setattr(reply.search, "_forward", no_inference)
    reply.refine(request, root, active, selected, np.zeros((1, 1, 3, 2), dtype=np.int32))

    np.testing.assert_array_equal(selected, [2])
    assert [row[2].actions for row in source.submissions] == [[309, 11, 13], [104, 11, 13]]
    assert reply.stats["unfinished_branches"] == 1
    assert reply.stats["simulated_actions"] == 6
    assert reply.stats["paired_worlds"] == 0
    assert reply.stats["changed_moves"] == 0


def test_refine_only_checks_active_candidate_turn_starts_with_close_visited_actions(monkeypatch):
    close = (6, 1, 7, 100)
    request, root, active, selected = make_root((close, close, close, close, (1, 0, 7, 100), (0, 0, 7, 100)))
    request["agent_id"][2] = 1
    active[3] = False
    reply = make_reply(TurnReplyConfig(visit_gap=0.25, turn_interval=1), rows=len(active))
    reply.advance(request, np.full(len(active), 309), np.arange(len(active)) == 1)
    attempted = []
    monkeypatch.setattr(reply, "_source", attempted.append)

    reply.refine(request, root, active, selected, np.zeros((len(active), 1, 3, 2), dtype=np.int32))

    assert attempted == [0]
    assert reply.stats["turn_starts"] == 3
    assert reply.stats["close_turns"] == 1
    assert reply.stats["unavailable_roots"] == 1
    np.testing.assert_array_equal(selected, [2] * len(active))


def test_refine_cooldown_counts_candidate_turns_and_skips_intermediate_checks(monkeypatch):
    candidate, root, active, selected = make_root()
    opponent = {**candidate, "to_play": np.array([0]), "agent_id": np.array([1])}
    reply = make_reply(TurnReplyConfig(turn_interval=3))
    attempted = []

    def record_attempt(row):
        attempted.append(int(reply.turns_seen[row]))
        return None

    monkeypatch.setattr(reply, "_source", record_attempt)
    particles = np.zeros((1, 1, 3, 2), dtype=np.int32)
    for _ in range(7):
        for request in (candidate, candidate, opponent):
            reply.refine(request, root, active, selected, particles)
            reply.advance(request, np.array([309]), active)

    assert attempted == [1, 4, 7]
    assert reply.stats["turn_starts"] == 7
    assert reply.stats["cooldown_turns"] == 4
    np.testing.assert_array_equal(selected, [2])


@pytest.mark.parametrize(("winner", "terminal_score"), [(1, 1.0), (0, -1.0), (-1, 0.0)])
def test_paired_replies_score_next_turn_from_roots_perspective_and_route_history(monkeypatch, winner, terminal_score):
    config = TurnReplyConfig()
    assert config.max_rollout_actions == 24
    model, opponent = object(), object()
    search = TurnReplySearch(
        model, opponent, torch.device("cpu"), candidates=2, particles=1, visible_action_history=8,
        max_rollout_actions=config.max_rollout_actions, belief_retries=0, belief_temperature=0.0,
    )
    first = DetachedWorld({309: ((1, 1, 0, 0, 1), (21, 31, 32), None)}, multiple_actions=True)
    second = DetachedWorld({104: ((1, 0), (), winner)})
    journal = evaluation.bounded_visible_events(SourceWorld(None), 8)
    inference = []

    def forward(routed_model, worlds, *, events):
        assert worlds == [first]
        moves = len(first.actions)
        inference.append((routed_model, moves, first.current_player(), events[0]["type_id"].tolist()))
        if moves == 4:
            return None, None, SimpleNamespace(value=torch.tensor([0.25]))
        return [{"actions": {"action_id": first.legal_action_ids_fast()}}], SimpleNamespace(
            action_mask=torch.tensor([[True, True]]),
        ), SimpleNamespace(policy_logits=torch.tensor([[1.0, 0.0]]))

    monkeypatch.setattr(search, "_forward", forward)
    result = search.score_paired_replies([first, second], [309, 104], [1, 1], [journal, journal])

    np.testing.assert_array_equal(result.scores, [[0.25, terminal_score]])
    assert first.actions == [309, 21, 31, 32]
    assert second.actions == [104]
    assert (result.simulated_actions, result.inference_rows, result.unfinished_branches) == (5, 4, 0)
    assert result.next_actions is None
    assert inference == [
        (model, 1, 1, [901, 101]),
        (opponent, 2, 0, [201, 202]),
        (opponent, 3, 0, [201, 202, 203]),
        (model, 4, 1, [901, 101, 102, 103, 104]),
    ]


def policy_output_for(worlds, values):
    legal = [world.legal_action_ids_fast() for world in worlds]
    mask = torch.arange(max(map(len, legal))) < torch.tensor([len(row) for row in legal])[:, None]
    logits = torch.zeros_like(mask, dtype=torch.float32)
    logits[:, 0] = 1.0
    return [{"actions": {"action_id": actions}} for actions in legal], SimpleNamespace(
        action_mask=mask,
    ), SimpleNamespace(policy_logits=logits, value=torch.tensor(values))


def test_zero_reply_value_routes_frozen_policies_and_keeps_terminal_results(monkeypatch):
    model, primary, archived = object(), object(), object()
    search = TurnReplySearch(
        model, primary, torch.device("cpu"), candidates=2, particles=1, visible_action_history=0,
        max_rollout_actions=2, belief_retries=0, belief_temperature=0.0,
    )
    worlds = [
        DetachedWorld({309: ((1, 0, 1, 0), (31, 41), None)}, multiple_actions=True),
        DetachedWorld({104: ((1, 0, 1, 0), (32, 51), 1)}, multiple_actions=True),
    ]
    routed = []

    def forward(active_model, branches, *, events):
        routed.append((active_model, [len(world.actions) for world in branches]))
        return policy_output_for(branches, [0.8] * len(branches))

    monkeypatch.setattr(search, "_forward", forward)
    reply = search.score_paired_replies(
        worlds, [309, 104], [1, 1], [{}, {}], prepare_followup=True,
        value_scale=0.0, opponent_models=[primary, archived],
    )
    np.testing.assert_array_equal(reply.scores, [[0.0, 0.0]])
    result = search.score_followup_turns(
        worlds, [1, 1], [{}, {}], reply.next_actions, reply.scores, max_actions=1, value_scale=0.0,
    )
    np.testing.assert_array_equal(result.scores, [[0.0, 1.0]])
    assert result.inference_rows == 0  # Cached actions and exact/zero values.
    assert routed == [(primary, [1]), (archived, [1]), (model, [2, 2])]


def test_refiner_ticks_unsearched_turns_and_discards_mirror_when_slot_resets():
    request, root, active, selected = make_root()
    reply = make_reply(TurnReplyConfig(third_turn_max_actions=12))
    reply.refine(request, root, active, selected, None, eligible=np.array([False]))
    assert reply.turns_seen[0] == 1
    reply.advance(request, np.array([309]), active)
    reply.sources[0] = object()
    reply.next_reply_turn[0] = 4
    reply.next_third_turn[0] = 7

    reply.reset_slots(np.array([0]), np.array([456]))

    assert reply.seeds[0] == 456
    assert reply.previous_players[0] == -1 and reply.turns_seen[0] == 0
    assert reply.next_reply_turn[0] == reply.next_third_turn[0] == 1
    assert not reply.sources and not reply.prefixes[0]
    assert reply.stats["turn_starts"] == 1


@pytest.mark.parametrize(("winner", "terminal_score"), [(1, 1.0), (0, -1.0), (-1, 0.0)])
def test_third_turn_uses_cached_action_and_stops_before_opponent_acts(monkeypatch, winner, terminal_score):
    model, opponent = object(), object()
    search = TurnReplySearch(
        model, opponent, torch.device("cpu"), candidates=2, particles=1, visible_action_history=8,
        max_rollout_actions=2, belief_retries=0, belief_temperature=0.0,
    )
    first = DetachedWorld({309: ((1, 0, 1, 1, 0), (31, 41, 42), None)}, multiple_actions=True)
    second = DetachedWorld({104: ((1, 0, 1, 0), (32, 51), winner)})
    journal = evaluation.bounded_visible_events(SourceWorld(None), 8)
    histories = [journal, journal]
    inference = []

    def forward(routed_model, worlds, *, events):
        moves = [len(world.actions) for world in worlds]
        inference.append((routed_model, moves, [world.current_player() for world in worlds],
                          [history["type_id"].tolist() for history in events]))
        if moves == [4]:
            assert worlds == [first]
            return None, None, SimpleNamespace(value=torch.tensor([0.75]))
        return policy_output_for(worlds, [0.25] * len(worlds))

    monkeypatch.setattr(search, "_forward", forward)
    reply = search.score_paired_replies(
        [first, second], [309, 104], [1, 1], histories, prepare_followup=True, capture_traces=True,
    )
    np.testing.assert_array_equal(reply.scores, [[0.25, 0.25]])
    np.testing.assert_array_equal(reply.next_actions, [41, 51])
    assert reply.simulated_actions == 4
    assert reply.inference_rows == 3
    assert reply.action_traces == ((309, 31), (104, 32))

    result = search.score_followup_turns([first, second], [1, 1], histories, reply.next_actions, reply.scores,
                                         max_actions=2, capture_traces=True)

    np.testing.assert_array_equal(result.scores, [[-0.75, terminal_score]])
    assert result.action_traces == ((41, 42), (51,))
    assert first.actions == [309, 31, 41, 42] and second.actions == [104, 32, 51]
    assert (result.simulated_actions, result.inference_rows, result.unfinished_branches) == (3, 2, 0)
    assert inference == [
        (opponent, [1], [0], [[201]]),
        (model, [2, 2], [1, 1], [[901, 101, 102], [901, 101, 102]]),
        (model, [3], [1], [[901, 101, 102, 103]]),
        (model, [4], [0], [[201, 202, 203, 204]]),
    ]


@pytest.mark.parametrize(("slow_action", "followup_values", "expected_choice"), [
    pytest.param(None, [-0.5, 0.5], 2, id="completed-decisive"),
    pytest.param(None, [0.0, -0.03125], 0, id="completed-indeterminate"),
    pytest.param(104, None, 0, id="alternate-timed-out"),
    pytest.param(309, None, 0, id="original-timed-out"),
])
def test_refine_third_turn_keeps_two_turn_choice_if_extension_is_inconclusive(
    monkeypatch, slow_action, followup_values, expected_choice,
):
    request, root, active, selected = make_root()
    max_actions = 12
    scripts = {}
    for action in (104, 309):
        extra_actions = max_actions + int(action == slow_action)
        players = (1, 0) + (1,) * extra_actions + (0,)
        scripts[action] = (players, (31, *range(41, 41 + extra_actions)), None)
    source = SourceWorld(request["map_tokens"][0], scripts)
    reply = make_reply(TurnReplyConfig(max_rollout_actions=2, third_turn_max_actions=max_actions))
    monkeypatch.setattr(evaluation, "_new_env", lambda *args, **kwargs: source)

    def forward(model, worlds, *, events):
        assert model is reply.search.model
        players = [world.current_player() for world in worlds]
        if players == [1, 1]:
            return policy_output_for(worlds, [0.0, 0.125])
        assert slow_action is None and players == [0, 0]
        return None, None, SimpleNamespace(value=torch.tensor(followup_values))

    monkeypatch.setattr(reply.search, "_forward", forward)
    reply.refine(request, root, active, selected, np.zeros((1, 1, 3, 2), dtype=np.int32))

    completed = slow_action is None
    np.testing.assert_array_equal(selected, [expected_choice])
    assert [len(row[2].actions) for row in source.submissions] == [2 + max_actions] * 2
    assert reply.stats["simulated_actions"] == 4
    assert reply.stats["third_turn_attempts"] == 1
    assert reply.stats["third_turn_simulated_actions"] == 2 * max_actions
    assert reply.stats["third_turn_scored"] == int(completed)
    assert reply.stats["third_turn_changed_moves"] == int(expected_choice == 2)
    assert reply.stats["third_turn_unfinished_branches"] == int(not completed)


def test_refine_third_turn_requires_small_absolute_gap_and_enforces_own_turn_cooldown(monkeypatch):
    candidate, root, active, selected = make_root()
    opponent = {**candidate, "to_play": np.array([0]), "agent_id": np.array([1])}
    source = SourceWorld(candidate["map_tokens"][0])
    reply = make_reply(TurnReplyConfig(turn_interval=1, third_turn_max_actions=12))
    monkeypatch.setattr(evaluation, "_new_env", lambda *args, **kwargs: source)
    attempted = []

    def score(worlds, actions, root_players, journals, *, prepare_followup=False):
        assert prepare_followup
        turn = reply.turns_seen[0]
        # A large advantage in either direction skips the third turn.
        gain = {1: 0.25, 2: -0.25}.get(turn, 0.125)
        return PairedTurnResult(np.array([[0.0, gain]]), 4, 2, 0, np.array([41, 51]))

    def followup(worlds, players, histories, first_actions, previous_scores, *, max_actions):
        attempted.append(int(reply.turns_seen[0]))
        assert max_actions == 12
        return PairedTurnResult(np.full((1, 2), np.nan), 24, 0, 2)

    monkeypatch.setattr(reply.search, "score_paired_replies", score)
    monkeypatch.setattr(reply.search, "score_followup_turns", followup)
    particles = np.zeros((1, 1, 3, 2), dtype=np.int32)
    for _ in range(10):
        for request in (candidate, candidate, opponent):
            selected[:] = 2
            reply.refine(request, root, active, selected, particles)
            reply.advance(request, np.array([309]), active)

    # Even unsuccessful attempts keep the six-own-turn interval in effect.
    assert attempted == [3, 9]
    assert reply.stats["scored_turns"] == 10
    assert reply.stats["third_turn_attempts"] == 2
    assert reply.stats["third_turn_scored"] == 0
