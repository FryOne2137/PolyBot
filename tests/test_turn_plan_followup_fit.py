from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from polybot.training import turn_plan_followup_fit
from polybot.training.flat_experiments import FlatImprovements
from polybot.training.flat_value import EncodedValuePosition


class _Candidate(nn.Module):
    def __init__(self):
        super().__init__()
        self.value_head = nn.Sequential(nn.Linear(2, 1, bias=False), nn.Tanh())
        nn.init.zeros_(self.value_head[0].weight)
        self.policy = nn.Linear(2, 2)
        self.config = SimpleNamespace(d_model=2)


def _pair(seed, *, sign=-1, root_scores=(-1.0, 1.0), move=10):
    key = seed, 0, 0, move
    return [EncodedValuePosition(np.asarray([sign * score, 0], np.float32), 3, sign * score, key, "opening", sign)
            for score in root_scores]


def _rows(seeds, **options):
    return [example for seed in seeds for example in _pair(seed, **options)]


def test_followup_fit_retains_the_original_model_and_learns_opposing_seat_values():
    candidate = _Candidate()
    original = deepcopy(candidate.state_dict())
    anchors = _rows((11, 12, 14, 15), sign=1)
    held_anchors = _rows((103, 104), sign=1)
    followup = _rows((11, 12, 13)) + _rows(range(20, 26), root_scores=(0.0, 0.0))
    held_followup = _rows((101, 102))
    settings = FlatImprovements(value_updates=6, value_batch_size=16, value_learning_rate=0.1)

    head, report = turn_plan_followup_fit.fit_turn_plan_followup_value(
        candidate, anchors, held_anchors, followup, held_followup, settings, seed=13, minimum_informative_pairs=2,
    )

    assert head is not None
    assert report["reason"] == "selection_improved" and report["selected_updates"] > 0
    assert (report["train_pairs"], report["followup_train_pairs_used"], report["two_turn_anchor_pairs"]) == (9, 6, 3)
    assert report["before"]["preference_accuracy"] == 0
    assert report["after"]["preference_accuracy"] == 1
    assert report["after"]["informative_gap_rmse"] < report["before"]["informative_gap_rmse"]
    assert report["two_turn_after"]["preference_accuracy"] == 1
    assert candidate.training
    assert all(torch.equal(value, original[name]) for name, value in candidate.state_dict().items())
    candidate.value_head.load_state_dict(head)
    local_values = candidate.value_head(torch.tensor([[1.0, 0.0], [-1.0, 0.0]])).flatten()
    assert local_values[0] > 0 > local_values[1]
    assert -local_values[1] > -local_values[0]


def test_followup_fit_validates_independence_across_horizons_and_maps():
    candidate = _Candidate()
    settings = FlatImprovements(value_updates=1, value_batch_size=4)
    train = _rows((11, 12))
    held = _rows((101, 102))
    with pytest.raises(ValueError, match="disjoint across horizons"):
        turn_plan_followup_fit.fit_turn_plan_followup_value(
            candidate, _pair(101, sign=1), [], train, held, settings, seed=13, minimum_informative_pairs=2,
        )
    with pytest.raises(ValueError, match="disjoint across horizons"):
        turn_plan_followup_fit.fit_turn_plan_followup_value(
            candidate, [], _pair(11, sign=1), train, held, settings, seed=13, minimum_informative_pairs=2,
        )

    head, report = turn_plan_followup_fit.fit_turn_plan_followup_value(
        candidate, [], [], train, _pair(101) + _pair(101, move=11), settings, seed=13, minimum_informative_pairs=2,
    )
    assert head is None
    assert report["reason"] == "insufficient_informative_pairs"
    assert report["selection_informative_pairs"] == 2
    assert report["selection_informative_maps"] == 1
    assert report["updates"] == 0


def test_followup_fit_does_not_select_a_step_on_tied_gap_improvements_alone(monkeypatch):
    candidate = _Candidate()
    original = deepcopy(candidate.value_head.state_dict())

    def fit(model, replay, selection, *args, update_callback, **kwargs):
        assert all(row.to_root_sign == -1 for row in selection)
        for step, all_rmse, informative_rmse in ((0, 1.0, 1.0), (1, 0.25, 1.2), (2, 0.75, 0.9)):
            with torch.no_grad():
                model.value_head[0].weight.fill_(step)
            update_callback("mse_delta", step, {"selection": {
                "valid": True, "preference_accuracy": 0.5, "value_mse": 1.0,
                "gap_rmse": all_rmse, "informative_gap_rmse": informative_rmse,
            }})
        model.value_head.load_state_dict(original)

    monkeypatch.setattr(turn_plan_followup_fit, "fit_paired_value_heads", fit)
    head, report = turn_plan_followup_fit.fit_turn_plan_followup_value(
        candidate, [], [], _rows((11, 12)), _rows((101, 102)), FlatImprovements(),
        seed=13, minimum_informative_pairs=2,
    )
    assert report["selected_updates"] == 2
    assert report["after"]["informative_gap_rmse"] == 0.9
    assert torch.all(head["0.weight"] == 2)
    assert torch.equal(candidate.value_head[0].weight, original["0.weight"])
