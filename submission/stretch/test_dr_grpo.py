"""Tests and worked hand-calculations for Bonus S4 (Dr.GRPO)."""

import pytest

from submission.stretch.dr_grpo import (
    compare_aggregations,
    dr_grpo_advantages,
    dr_grpo_aggregate_loss,
    dr_grpo_batch_loss,
)


def test_hand_worked_aggregation_comparison():
    """Verify exact hand-worked numbers across GRPO, DAPO, and Dr.GRPO."""
    per_token = [[-1.0], [1.0, 1.0, 1.0]]
    mask = [[1], [1, 1, 1]]
    out = compare_aggregations(per_token, mask, max_len=4)
    assert out["grpo"] == pytest.approx(0.0)
    assert out["dapo"] == pytest.approx(0.5)
    assert out["dr_grpo"] == pytest.approx(0.25)


def test_hand_worked_end_to_end_dr_grpo():
    """End-to-end hand calculation with G=4, rewards=[1, 0, 0, 1], max_len=4.

    1. Group mean = 0.5 -> unscaled advantages = [+0.5, -0.5, -0.5, +0.5], zero_std = 0.0
    2. Ratios (eps_low = eps_high = 0.2, clip range [0.8, 1.2]):
       - seq 0 (adv=+0.5): ratios [1.25, 1.0] -> clipped [1.2, 1.0]
         losses = [-min(0.625, 0.6), -min(0.5, 0.5)] = [-0.6, -0.5] -> sum = -1.1
       - seq 1 (adv=-0.5): ratios [0.75] -> clipped [0.8]
         losses = [-min(-0.375, -0.4)] = [+0.4] -> sum = +0.4
       - seq 2 (adv=-0.5): ratios [1.1, 1.0] with mask [1, 0]
         token 0 loss = -min(-0.55, -0.55) = +0.55 (token 1 masked out) -> sum = +0.55
       - seq 3 (adv=+0.5): ratios [0.9] -> loss = -0.45 -> sum = -0.45
    3. Total masked loss = -1.1 + 0.4 + 0.55 - 0.45 = -0.60
    4. Dr.GRPO denominator = N * max_len = 4 * 4 = 16 -> loss = -0.60 / 16 = -0.0375
    """
    rewards = [1.0, 0.0, 0.0, 1.0]
    ratios = [[1.25, 1.0], [0.75], [1.1, 1.0], [0.9]]
    mask = [[1, 1], [1], [1, 0], [1]]

    loss, advs, zero_std = dr_grpo_batch_loss(
        ratios=ratios, rewards=rewards, mask=mask, G=4, max_len=4, eps_low=0.2
    )
    assert advs == pytest.approx([0.5, -0.5, -0.5, 0.5])
    assert zero_std == 0.0
    assert loss == pytest.approx(-0.0375)


def test_dr_grpo_eliminates_difficulty_bias():
    """Low-variance group [1.0, 1.0, 1.0, 0.9] keeps small advantage (-0.075) instead of blowing up."""
    advs, zero_std = dr_grpo_advantages([1.0, 1.0, 1.0, 0.9], G=4)
    assert zero_std == 0.0
    assert advs == pytest.approx([0.025, 0.025, 0.025, -0.075])


def test_dr_grpo_validation():
    assert dr_grpo_aggregate_loss([], [], max_len=128) == 0.0
    with pytest.raises(ValueError):
        dr_grpo_aggregate_loss([[1.0]], [[1]], max_len=0)
    with pytest.raises(ValueError):
        dr_grpo_aggregate_loss([[1.0]], [[2]], max_len=4)
