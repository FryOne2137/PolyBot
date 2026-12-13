import pytest
import torch

from polybot.config import MCTSConfig, TrainingConfig
from polybot.planning.turn_reply import TurnReplyConfig
from polybot.training import mcts_value_stage_arena as arena


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = torch.nn.Linear(1, 1)
        self.value_head = torch.nn.Linear(1, 1)


@pytest.fixture
def heads():
    candidate, opponent = Model(), Model().eval()
    current = candidate.value_head.state_dict()
    # `new` intentionally aliases the original parameters. The evaluator
    # must snapshot it before the old head is loaded.
    with torch.no_grad():
        candidate.value_head.bias.fill_(2.0)
    old = {key: value.detach().clone() for key, value in current.items()}
    old["bias"].fill_(-1.0)
    return candidate, opponent, old, current


def _play_scores(monkeypatch, scores, *, truncate=None, invalid=None):
    calls = []

    def play(candidate, opponent, training, mcts, games, **kwargs):
        scale = kwargs["leaf_value_scale"]
        head = candidate.value_head.bias.item()
        name = "zero" if scale == 0 else "old" if head < 0 else "new"
        schedule = kwargs["map_seeds"]
        calls.append((name, kwargs, opponent, mcts, training))
        assert not candidate.training and not opponent.training
        torch.rand(3)
        if name == invalid:
            return {"valid": False, "invalid_reason": "belief recovery failed", "completed_games": 0}
        for index, seed in enumerate(schedule):
            kwargs["game_callback"]({
                "map_seed": seed,
                "model_a_player": index % 2,
                "score_a": scores[name](seed, index % 2),
                "truncated": truncate == (name, seed, index % 2),
            })
        return {"valid": True, "evaluated_map_seeds": schedule, "completed_games": games}

    monkeypatch.setattr(arena, "evaluate_matches_pool", play)
    return calls


def _constant_scores(old=0.0, new=1.0, zero=0.5):
    return {
        name: (lambda seed, side, value=value: value)
        for name, value in (("old", old), ("new", new), ("zero", zero))
    }


def _evaluate(heads, map_seeds=tuple(range(100, 112)), **kwargs):
    candidate, opponent, old, new = heads
    return arena.evaluate_gameplay_value_stage(
        candidate, opponent, TrainingConfig(seed=42), MCTSConfig(simulations=32),
        map_seeds, old_head=old, new_head=new, **kwargs,
    )


@pytest.mark.parametrize("with_turn_reply", (False, True))
def test_value_arena_changes_only_head_and_restores_rng_and_modes(heads, monkeypatch, with_turn_reply):
    calls = _play_scores(monkeypatch, _constant_scores())
    candidate, opponent, _, _ = heads
    encoder = candidate.encoder.weight.detach().clone()
    rng_state = torch.get_rng_state()
    turn_reply = TurnReplyConfig(third_turn_max_actions=12) if with_turn_reply else None
    report = _evaluate(heads, leaf_value_scale=0.25, opponent_value_scale=0.75, belief_retries=2,
                       turn_reply=turn_reply)

    assert report["accepted"] and report["valid"]
    assert [name for name, *_ in calls] == ["old", "new", "zero"]
    assert [args["leaf_value_scale"] for _, args, *_ in calls] == [0.25, 0.25, 0.0]
    assert all(args["opponent_leaf_value_scale"] == 0.75 for _, args, *_ in calls)
    assert all(args["belief_retries"] == 2 for _, args, *_ in calls)
    assert all(not args["model_b_uses_mcts"] and not args["replace_failed_pairs"] for _, args, *_ in calls)
    assert all(args["map_seeds"] == [seed for seed in range(100, 112) for _ in range(2)] for _, args, *_ in calls)
    assert all(frozen is opponent and mcts.simulations == 32 for _, _, frozen, mcts, _ in calls)
    if turn_reply is None:
        assert all("turn_reply" not in args for _, args, *_ in calls)
    else:
        assert all(args["turn_reply"] is turn_reply for _, args, *_ in calls)
        assert [args["turn_reply_value_scale"] for _, args, *_ in calls] == [1.0, 1.0, 0.0]
        assert report["turn_reply_value_scales"] == {"old": 1.0, "new": 1.0, "zero": 0.0}
    assert report["comparisons"]["new_vs_zero"]["gain_lower"] == pytest.approx(0.5)
    assert report["comparisons"]["new_vs_old"]["gain"] == pytest.approx(1.0)
    assert torch.equal(torch.get_rng_state(), rng_state)
    assert torch.equal(candidate.encoder.weight, encoder)
    assert candidate.training and not opponent.training
    assert candidate.value_head.bias.item() == 2.0


def test_value_arena_requires_beating_both_controls(heads, monkeypatch):
    _play_scores(monkeypatch, _constant_scores(old=0, new=0.5, zero=0.5))
    report = _evaluate(heads)

    assert report["valid"] and not report["accepted"]
    assert report["comparisons"]["new_vs_old"]["passed"]
    assert not report["comparisons"]["new_vs_zero"]["passed"]
    assert report["reason"] == "new_value_not_better_than_both"


def test_value_arena_pairs_terminal_results_and_rejects_invalid_arms(heads, monkeypatch):
    _play_scores(monkeypatch, _constant_scores(), truncate=("old", 100, 0))
    report = _evaluate(heads, min_paired_maps=11)
    assert report["accepted"]
    assert report["truncated_map_seeds"] == [100]
    assert report["arms"]["old"]["truncated_games"] == 1
    assert report["compared_games_per_arm"] == 22
    assert not _evaluate(heads, max_truncated_fraction=0)["accepted"]

    _play_scores(monkeypatch, _constant_scores(), invalid="zero")
    report = _evaluate(heads)
    assert not report["accepted"] and not report["valid"]
    assert report["reason"] == "invalid_evaluation"
    assert report["arms"]["zero"]["invalid_reason"] == "belief recovery failed"


def test_value_arena_does_not_promote_on_two_lucky_maps(heads, monkeypatch):
    _play_scores(monkeypatch, _constant_scores())
    report = _evaluate(heads, map_seeds=(100, 101), min_paired_maps=2)
    assert report["valid"] and not report["accepted"]
    assert report["comparisons"]["new_vs_zero"]["sign_test_p"] == pytest.approx(0.25)
