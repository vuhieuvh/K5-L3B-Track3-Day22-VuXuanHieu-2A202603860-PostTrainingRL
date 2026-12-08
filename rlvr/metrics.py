"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _is_valid_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _is_nonempty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not (_is_valid_int(n) and _is_valid_int(c) and _is_valid_int(k)):
        raise ValueError("n, c, and k must be ints (not bool)")
    if n < 1 or not (1 <= k <= n) or not (0 <= c <= n):
        raise ValueError(f"Invalid parameters: n={n}, c={c}, k={k}")
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not (isinstance(a, dict) and isinstance(b, dict) and isinstance(families, dict)):
        raise ValueError("a, b, and families must be dicts")
    if not _is_valid_int(iters) or iters < 1:
        raise ValueError(f"Invalid iters: {iters!r}")
    if not _is_valid_int(seed):
        raise ValueError(f"Invalid seed: {seed!r}")

    keys_a = set(a.keys())
    if not keys_a or keys_a != set(b.keys()) or keys_a != set(families.keys()):
        raise ValueError("a, b, and families must have the same non-empty set of IDs")

    by_family: dict[str, list[tuple[str, float]]] = {}
    all_deltas: list[float] = []
    for row_id in keys_a:
        if not _is_nonempty_str(row_id):
            raise ValueError(f"Invalid ID: {row_id!r}")
        va, vb, fam = a[row_id], b[row_id], families[row_id]
        if not _is_finite_number(va) or not _is_finite_number(vb):
            raise ValueError(f"Non-finite value for ID {row_id!r}")
        if not _is_nonempty_str(fam):
            raise ValueError(f"Invalid family for ID {row_id!r}: {fam!r}")
        delta = float(va) - float(vb)
        all_deltas.append(delta)
        by_family.setdefault(fam, []).append((row_id, delta))

    family_deltas: list[list[float]] = []
    for fam in sorted(by_family.keys()):
        items = sorted(by_family[fam], key=lambda item: item[0])
        family_deltas.append([d for _, d in items])

    total_n = len(all_deltas)
    point_est = sum(all_deltas) / total_n

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        acc = 0.0
        for deltas in family_deltas:
            m = len(deltas)
            for _ in range(m):
                acc += deltas[rng.randrange(m)]
        boot_means.append(acc / total_n)

    boot_means.sort()
    lo_idx = math.ceil(0.025 * iters) - 1
    hi_idx = math.ceil(0.975 * iters) - 1
    return (float(point_est), float(boot_means[lo_idx]), float(boot_means[hi_idx]))


def _compute_metrics(group_rows: list[dict], ks: list[int]) -> dict:
    by_id: dict[str, list[dict]] = {}
    greedy_rows: list[dict] = []
    for row in group_rows:
        by_id.setdefault(row["id"], []).append(row)
        if row["greedy"]:
            greedy_rows.append(row)

    out: dict[str, float] = {}
    num_ids = len(by_id)
    for k in ks:
        pass_vals = []
        for id_rows in by_id.values():
            sampled = [r for r in id_rows if not r["greedy"]]
            n = len(sampled)
            c = sum(r["correct"] for r in sampled)
            pass_vals.append(pass_at_k(n, c, k))
        out[f"pass_at_{k}"] = float(sum(pass_vals) / num_ids)

    out["greedy_accuracy"] = float(sum(r["correct"] for r in greedy_rows) / len(greedy_rows))
    total_rows = len(group_rows)
    out["format_rate"] = float(sum(1 for r in group_rows if r["formatted"]) / total_rows)
    out["truncation_rate"] = float(sum(1 for r in group_rows if r["truncated"]) / total_rows)
    out["mean_length"] = float(sum(r["length"] for r in group_rows) / total_rows)
    return out


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    if isinstance(k_list, (str, bytes, dict)):
        raise ValueError("k_list must be a sequence of positive unique ints")
    try:
        ks = list(k_list)
    except TypeError as exc:
        raise ValueError("k_list must be an iterable of positive unique ints") from exc

    if not ks:
        raise ValueError("k_list must not be empty")
    seen_k: set[int] = set()
    for k in ks:
        if not _is_valid_int(k) or k < 1:
            raise ValueError(f"Invalid k in k_list: {k!r}")
        if k in seen_k:
            raise ValueError(f"Duplicate k in k_list: {k!r}")
        seen_k.add(k)

    if not rows:
        return {}

    by_ckpt: dict[str, list[dict]] = {}
    pair_families: dict[tuple[str, str], str] = {}
    pair_sample_idxs: dict[tuple[str, str], set[int]] = {}
    pair_counts: dict[tuple[str, str], list[int]] = {}  # [num_sampled, num_greedy]

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict")
        ckpt = row.get("checkpoint")
        fam = row.get("family")
        row_id = row.get("id")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")

        if not _is_nonempty_str(ckpt):
            raise ValueError(f"Invalid checkpoint: {ckpt!r}")
        if not _is_nonempty_str(fam):
            raise ValueError(f"Invalid family: {fam!r}")
        if not _is_nonempty_str(row_id):
            raise ValueError(f"Invalid id: {row_id!r}")
        if not _is_valid_int(sample_idx) or sample_idx < 0:
            raise ValueError(f"Invalid sample_idx: {sample_idx!r}")
        if not (isinstance(greedy, bool) and isinstance(formatted, bool) and isinstance(truncated, bool)):
            raise ValueError("greedy, formatted, and truncated must be bool")
        if not _is_valid_int(correct) or correct not in (0, 1):
            raise ValueError(f"Invalid correct: {correct!r}")
        if not _is_valid_int(length) or length < 0:
            raise ValueError(f"Invalid length: {length!r}")

        pair = (ckpt, row_id)
        if pair in pair_families:
            if pair_families[pair] != fam:
                raise ValueError(f"Conflicting families for {pair}: {pair_families[pair]!r} vs {fam!r}")
        else:
            pair_families[pair] = fam
            pair_sample_idxs[pair] = set()
            pair_counts[pair] = [0, 0]

        if sample_idx in pair_sample_idxs[pair]:
            raise ValueError(f"Duplicate sample_idx {sample_idx} for {pair}")
        pair_sample_idxs[pair].add(sample_idx)

        if greedy:
            pair_counts[pair][1] += 1
        else:
            pair_counts[pair][0] += 1

        by_ckpt.setdefault(ckpt, []).append(row)

    max_k = max(ks)
    for pair, (num_sampled, num_greedy) in pair_counts.items():
        if num_sampled < 1:
            raise ValueError(f"Missing non-greedy samples for {pair}")
        if num_greedy != 1:
            raise ValueError(f"Expected exactly 1 greedy sample for {pair}, got {num_greedy}")
        if max_k > num_sampled:
            raise ValueError(f"k={max_k} exceeds number of samples ({num_sampled}) for {pair}")

    result: dict[str, dict] = {}
    for ckpt in sorted(by_ckpt.keys()):
        ckpt_rows = by_ckpt[ckpt]
        summary = _compute_metrics(ckpt_rows, ks)
        by_fam_rows: dict[str, list[dict]] = {}
        for r in ckpt_rows:
            by_fam_rows.setdefault(r["family"], []).append(r)
        summary["by_family"] = {
            fam: _compute_metrics(by_fam_rows[fam], ks)
            for fam in sorted(by_fam_rows.keys())
        }
        result[ckpt] = summary

    return result
