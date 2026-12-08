"""Bonus S4: Dr.GRPO (Done Right GRPO) objective variant in pure Python stdlib.

Reference: Liu et al. (2025), "Understanding R1-Zero-Like Training: A Critical Perspective".

Two key changes vs standard GRPO:
1. Unscaled group advantages: A_i = r_i - mean(r_group) (removes 1 / std_g division,
   eliminating question-difficulty bias where low-variance groups get inflated updates).
2. Constant-denominator loss aggregation: divide summed masked per-token surrogate loss
   by (N * max_len) instead of per-sequence length |o_i|, eliminating response-length bias.
"""

import math

from rlvr.objectives import aggregate_loss, clipped_token_loss, group_advantages


def _is_valid_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def dr_grpo_advantages(rewards: list[float], G: int) -> tuple[list[float], float]:
    """Compute Dr.GRPO unnormalized advantages (r_i - mean_g) and zero-std group ratio."""
    return group_advantages(rewards, G=G, scale="none")


def dr_grpo_aggregate_loss(
    per_token: list[list[float]],
    mask: list[list[int]],
    max_len: int,
) -> float:
    """Aggregate masked per-token losses with fixed denominator N * max_len.

    Hand-worked example:
        per_token = [[-1.0], [1.0, 1.0, 1.0]], mask = [[1], [1, 1, 1]], max_len = 4
        - GRPO:    ((-1/1) + (3/3)) / 2 = 0.0
        - DAPO:    (-1 + 1 + 1 + 1) / 4 = 0.5
        - Dr.GRPO: (-1 + 1 + 1 + 1) / (2 * 4) = 0.25
    """
    if not _is_valid_int(max_len) or max_len < 1:
        raise ValueError(f"max_len must be a positive int, got {max_len!r}")
    if not isinstance(per_token, list) or not isinstance(mask, list):
        raise ValueError("per_token and mask must be lists")
    if len(per_token) != len(mask):
        raise ValueError("per_token and mask must have equal length")
    if not per_token:
        return 0.0

    total_loss = 0.0
    for pt_row, m_row in zip(per_token, mask):
        if not isinstance(pt_row, list) or not isinstance(m_row, list):
            raise ValueError("Rows must be lists")
        if len(pt_row) != len(m_row):
            raise ValueError("Row length mismatch")
        for val, m in zip(pt_row, m_row):
            if not _is_finite_number(val):
                raise ValueError(f"Invalid token loss: {val!r}")
            if not _is_valid_int(m) or m not in (0, 1):
                raise ValueError(f"Invalid mask value: {m!r}")
            if m == 1:
                total_loss += float(val)

    return float(total_loss / (len(per_token) * max_len))


def dr_grpo_batch_loss(
    ratios: list[list[float]],
    rewards: list[float],
    mask: list[list[int]],
    G: int,
    max_len: int,
    eps_low: float = 0.2,
    eps_high: float | None = None,
) -> tuple[float, list[float], float]:
    """End-to-end Dr.GRPO batch loss returning (loss, advantages, zero_std_ratio)."""
    if len(ratios) != len(rewards) or len(ratios) != len(mask):
        raise ValueError("ratios, rewards, and mask must have the same batch size")
    advs, zero_std = dr_grpo_advantages(rewards, G=G)
    per_token = [
        [clipped_token_loss(r, adv, eps_low=eps_low, eps_high=eps_high) for r in row]
        for row, adv in zip(ratios, advs)
    ]
    loss = dr_grpo_aggregate_loss(per_token, mask, max_len=max_len)
    return loss, advs, zero_std


def compare_aggregations(
    per_token: list[list[float]],
    mask: list[list[int]],
    max_len: int,
) -> dict[str, float]:
    """Compare GRPO, DAPO, and Dr.GRPO loss aggregation on the same batch."""
    return {
        "grpo": aggregate_loss(per_token, mask, "grpo"),
        "dapo": aggregate_loss(per_token, mask, "dapo"),
        "dr_grpo": dr_grpo_aggregate_loss(per_token, mask, max_len=max_len),
    }
