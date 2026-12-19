from math import log

import numpy as np
import pytest
import torch

from polybot.training.turn_plan_policy import TurnPlanPolicyTarget, anchored_policy_loss


@pytest.mark.parametrize(("preference", "direction"), [(0.8, 1), (0.2, -1)])
def test_paired_policy_update_moves_log_odds_toward_preferred_action(preference, direction):
    head = torch.nn.Linear(3, 1, bias=False)
    torch.nn.init.zeros_(head.weight)
    pair = TurnPlanPolicyTarget(torch.eye(3), torch.full((3,), 1 / 3), 0, 1, preference, 0.25)
    loss = anchored_policy_loss(head, [pair], torch.device("cpu"), anchor_weight=0.0)
    loss.backward()
    gradient = head.weight.grad[0]
    np.testing.assert_allclose(gradient, [-direction * 0.075, direction * 0.075, 0.0], atol=1e-7)


def test_pairs_and_single_targets_keep_full_legal_anchor_in_one_batch():
    head = torch.nn.Linear(3, 1, bias=False)
    torch.nn.init.zeros_(head.weight)
    pair = TurnPlanPolicyTarget(torch.eye(3), torch.tensor([0.2, 0.3, 0.5]), 0, 1, 0.75, 0.25)
    single = TurnPlanPolicyTarget(torch.eye(3)[:2], torch.tensor([0.4, 0.6]), 1)
    loss = anchored_policy_loss(head, [pair, single], torch.device("cpu"), anchor_weight=0.5)
    assert float(loss.detach()) == pytest.approx((1.25 * log(2) + log(3) + log(2)) / 4)
    loss.backward()
    # The unpaired third action still receives an anchor gradient and its
    # padded occurrence in the shorter example does not introduce NaNs.
    assert torch.isfinite(head.weight.grad).all()
    assert head.weight.grad[0, 2] == pytest.approx((1 / 3 - 0.5) / 4)


@pytest.mark.parametrize("given", [
    {"index": -1},
    {"index": 2},
    {"comparison_index": 0},
    {"comparison_index": 2},
    {"comparison_index": 1, "preference": float("nan")},
    {"comparison_index": 1, "preference": 1.01},
    {"comparison_index": 1, "preference_weight": 0.0},
])
def test_policy_target_rejects_invalid_pair_metadata(given):
    with pytest.raises(ValueError):
        TurnPlanPolicyTarget(torch.eye(2), torch.full((2,), 0.5), **({"index": 0} | given))


@pytest.mark.parametrize(("features", "targets"), [
    (None, torch.zeros(1, 2)),
    (torch.zeros(1, 2, 3), None),
    (torch.zeros(2, 3), torch.zeros(1, 2)),
    (torch.zeros(1, 2, 3), torch.zeros(2, 2)),
    (torch.zeros(1, 2, 3), torch.full((1, 2), 1.1)),
    (torch.full((1, 2, 3), float("nan")), torch.zeros(1, 2)),
])
def test_policy_target_rejects_invalid_paired_leaf_values(features, targets):
    with pytest.raises(ValueError, match="paired leaf values"):
        TurnPlanPolicyTarget(
            torch.eye(2), torch.full((2,), 0.5), 0, comparison_index=1,
            value_features=features, value_targets=targets,
        )
