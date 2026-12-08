"""Scalar exercises for grouped policy objectives."""

import math


def _is_valid_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _sample_std(values: list[float]) -> float:
    n = len(values)
    if n <= 1:
        return 0.0
    mean = sum(values) / n
    var = sum((x - mean) ** 2 for x in values) / (n - 1)
    return math.sqrt(var)


def group_advantages(rewards: list[float], G: int, scale: str = "group",
                     eps: float = 1e-4) -> tuple[list[float], float]:
    """Trả (advantage theo thứ tự, tỷ lệ nhóm zero-std), xem slide 54–57.

    rewards là list số hữu hạn, G là int dương, độ dài là bội của G,
    eps hữu hạn và không âm. Không nhận bool cho tham số số. Ngoài miền
    hoặc scale khác group, batch, none gây ValueError. List rỗng trả
    ([], 0.0). Chia nhóm liên tiếp, luôn trừ trung bình từng nhóm.
    scale=group chia cho std mẫu của nhóm + eps, scale=batch chia cho std
    mẫu của toàn batch + eps, scale=none chỉ trừ trung bình. Std mẫu (sample
    std) chia cho N - 1; nhóm một phần tử có std = 0. Nếu mẫu số bằng 0 thì
    advantage là 0. Đếm nhóm zero-std khi std <= 1e-8 (khớp log của TRL):
    scale=group và none dùng std của nhóm, scale=batch dùng std batch cho
    mọi nhóm. Ngưỡng 1e-8 chỉ dùng để đếm, không thay mẫu số std + eps.
    Ví dụ [1, 0, 0, 1] với G=4 cho ±0.865875430 và tỷ lệ zero-std 0.0.
    """
    if not isinstance(rewards, list):
        raise ValueError("rewards must be a list of finite numbers")
    for r in rewards:
        if not _is_finite_number(r):
            raise ValueError(f"Invalid reward value: {r!r}")
    if not _is_valid_int(G) or G < 1:
        raise ValueError(f"Invalid G: {G!r}")
    if not _is_finite_number(eps) or eps < 0.0:
        raise ValueError(f"Invalid eps: {eps!r}")
    if scale not in ("group", "batch", "none"):
        raise ValueError(f"Invalid scale: {scale!r}")
    if len(rewards) % G != 0:
        raise ValueError("len(rewards) must be a multiple of G")

    if not rewards:
        return ([], 0.0)

    vals = [float(r) for r in rewards]
    eps_f = float(eps)
    batch_std = _sample_std(vals) if scale == "batch" else 0.0

    num_groups = len(vals) // G
    zero_std_groups = 0
    advantages: list[float] = []

    for idx in range(0, len(vals), G):
        group = vals[idx : idx + G]
        mean_g = sum(group) / G
        std_g = _sample_std(group)

        check_std = batch_std if scale == "batch" else std_g
        if check_std <= 1e-8:
            zero_std_groups += 1

        if scale == "group":
            denom = std_g + eps_f
        elif scale == "batch":
            denom = batch_std + eps_f
        else:
            denom = 1.0

        if denom == 0.0:
            advantages.extend(0.0 for _ in group)
        else:
            advantages.extend((r - mean_g) / denom for r in group)

    return (advantages, float(zero_std_groups / num_groups))


def clipped_token_loss(ratio: float, adv: float, eps_low: float = 0.2,
                       eps_high: float | None = None) -> float:
    """Trả surrogate loss (một số thực) của một token, xem slide 43–44 và 61.

    ratio là số hữu hạn không âm, adv hữu hạn có thể âm. Hai epsilon
    hữu hạn không âm, eps_high=None dùng eps_low. Ngoài miền hoặc bool
    gây ValueError. Clip ratio vào [1 - eps_low, 1 + eps_high], tính cả
    ratio * adv và clipped_ratio * adv, lấy min rồi đổi dấu. Ví dụ ratio=1.25,
    adv=1 với biên mặc định cho -1.2. Ratio=0.75, adv=-1 cho 0.8.
    """
    if not _is_finite_number(ratio) or ratio < 0.0:
        raise ValueError(f"Invalid ratio: {ratio!r}")
    if not _is_finite_number(adv):
        raise ValueError(f"Invalid adv: {adv!r}")
    if not _is_finite_number(eps_low) or eps_low < 0.0:
        raise ValueError(f"Invalid eps_low: {eps_low!r}")
    if eps_high is None:
        eps_high_val = float(eps_low)
    else:
        if not _is_finite_number(eps_high) or eps_high < 0.0:
            raise ValueError(f"Invalid eps_high: {eps_high!r}")
        eps_high_val = float(eps_high)

    r_val = float(ratio)
    a_val = float(adv)
    lo = 1.0 - float(eps_low)
    hi = 1.0 + eps_high_val
    clipped = min(max(r_val, lo), hi)
    return float(-min(r_val * a_val, clipped * a_val))


def aggregate_loss(per_token: list[list[float]], mask: list[list[int]], loss_type: str) -> float:
    """Trả loss gộp trên một batch, xem slide 56 và 63.

    Hai list lồng nhau phải trùng kích thước theo từng hàng, token loss
    là số hữu hạn và mask là int 0 hoặc 1. Dữ liệu sai hoặc loss_type
    ngoài grpo và dapo gây ValueError. Chỉ lấy token mask=1.
    grpo lấy trung bình token được giữ của từng completion rồi trung
    bình đều các completion, kể cả completion rỗng hoặc toàn mask 0
    có giá trị 0. dapo chia tổng loss được giữ cho tổng số token được
    giữ, hoặc trả 0.0 nếu mẫu số bằng 0. Hai list rỗng trả 0.0.
    Ví dụ [[-1],[1,1,1]] với toàn mask 1 cho GRPO 0.0 và DAPO 0.5.
    """
    if not isinstance(per_token, list) or not isinstance(mask, list):
        raise ValueError("per_token and mask must be lists")
    if len(per_token) != len(mask):
        raise ValueError("per_token and mask must have the same number of rows")
    if loss_type not in ("grpo", "dapo"):
        raise ValueError(f"Invalid loss_type: {loss_type!r}")

    validated_rows: list[list[float]] = []
    for pt_row, m_row in zip(per_token, mask):
        if not isinstance(pt_row, list) or not isinstance(m_row, list):
            raise ValueError("Each row in per_token and mask must be a list")
        if len(pt_row) != len(m_row):
            raise ValueError("Row length mismatch between per_token and mask")
        kept: list[float] = []
        for val, m in zip(pt_row, m_row):
            if not _is_finite_number(val):
                raise ValueError(f"Invalid token loss: {val!r}")
            if not _is_valid_int(m) or m not in (0, 1):
                raise ValueError(f"Invalid mask value: {m!r}")
            if m == 1:
                kept.append(float(val))
        validated_rows.append(kept)

    if not validated_rows:
        return 0.0

    if loss_type == "grpo":
        row_means = [sum(kept) / len(kept) if kept else 0.0 for kept in validated_rows]
        return float(sum(row_means) / len(row_means))

    total_loss = sum(sum(kept) for kept in validated_rows)
    total_tokens = sum(len(kept) for kept in validated_rows)
    if total_tokens == 0:
        return 0.0
    return float(total_loss / total_tokens)
