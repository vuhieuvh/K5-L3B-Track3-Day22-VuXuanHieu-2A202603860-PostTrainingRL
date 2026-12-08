"""Split tasks and calibrate offline group sampling."""

from collections import deque
import json
import math

from rlvr.prompting import prompt_hash

_VALID_SPLITS = ("train_pool", "dev", "heldout")
_SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}


def _is_valid_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_nonempty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr must be a str")

    n = len(expr)
    pos = 0

    def skip_ws() -> None:
        nonlocal pos
        while pos < n and expr[pos].isspace():
            pos += 1

    def is_ascii_digit(ch: str) -> bool:
        return "0" <= ch <= "9"

    def parse_primary() -> str:
        nonlocal pos
        skip_ws()
        if pos >= n:
            raise ValueError(f"Unexpected end of expression: {expr!r}")

        ch = expr[pos]
        if ch == "(":
            pos += 1
            inner = parse_expr()
            skip_ws()
            if pos >= n or expr[pos] != ")":
                raise ValueError(f"Missing closing parenthesis in: {expr!r}")
            pos += 1
            return inner

        start = pos
        if ch == "-":
            if pos + 1 >= n or not is_ascii_digit(expr[pos + 1]):
                raise ValueError(f"Invalid unary minus at pos {pos} in: {expr!r}")
            pos += 1
            while pos < n and is_ascii_digit(expr[pos]):
                pos += 1
            return str(int(expr[start:pos]))

        if is_ascii_digit(ch):
            while pos < n and is_ascii_digit(expr[pos]):
                pos += 1
            return str(int(expr[start:pos]))

        raise ValueError(f"Unexpected character {ch!r} at pos {pos} in: {expr!r}")

    def parse_term() -> str:
        nonlocal pos
        left = parse_primary()
        while True:
            skip_ws()
            if pos < n and expr[pos] == "*":
                pos += 1
                right = parse_primary()
                a, b = (left, right) if left <= right else (right, left)
                left = f"({a}*{b})"
            else:
                break
        return left

    def parse_expr() -> str:
        nonlocal pos
        left = parse_term()
        while True:
            skip_ws()
            if pos < n and expr[pos] in ("+", "-"):
                op = expr[pos]
                pos += 1
                right = parse_term()
                if op == "+":
                    a, b = (left, right) if left <= right else (right, left)
                    left = f"({a}+{b})"
                else:
                    left = f"({left}-{right})"
            else:
                break
        return left

    result = parse_expr()
    skip_ws()
    if pos != n:
        raise ValueError(f"Unexpected trailing token at pos {pos} in: {expr!r}")
    return result


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    if not isinstance(heldout_families, (tuple, list, set, frozenset)):
        raise ValueError("heldout_families must be a collection of family names")
    for fam in heldout_families:
        if not _is_nonempty_str(fam):
            raise ValueError("Each heldout family must be a non-empty str")
    heldout_set = set(heldout_families)

    prepared: list[tuple[tuple[str, int, str], dict, str, str, str]] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict")
        row_id = row.get("id")
        family = row.get("family")
        expr = row.get("expr")
        prompt = row.get("prompt")
        split = row.get("split")

        if not _is_nonempty_str(row_id):
            raise ValueError("Row id must be a non-empty str")
        if not _is_nonempty_str(family):
            raise ValueError("Row family must be a non-empty str")
        if not isinstance(expr, str):
            raise ValueError("Row expr must be a str")
        if not isinstance(prompt, list) or not all(isinstance(m, dict) for m in prompt):
            raise ValueError("Row prompt must be a list of message dicts")
        if not isinstance(split, str) or split not in _VALID_SPLITS:
            raise ValueError(f"Invalid split: {split!r}")

        if family in heldout_set:
            target_split = "heldout"
        else:
            if split not in ("train_pool", "dev"):
                raise ValueError(
                    f"Non-heldout family {family!r} cannot have split {split!r}"
                )
            target_split = split

        try:
            fp = expr_fingerprint(expr)
            p_hash = prompt_hash(prompt)
            canonical_row = json.dumps(row, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid row content for id={row_id!r}: {exc}") from exc

        sort_key = (row_id, _SPLIT_PRIORITY[target_split], canonical_row)
        prepared.append((sort_key, row, target_split, p_hash, fp))

    prepared.sort(key=lambda item: item[0])

    splits: dict[str, list[dict]] = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    seen_fps: set[str] = set()

    for _, row, target_split, p_hash, fp in prepared:
        row_id = row["id"]
        if row_id in seen_ids or p_hash in seen_prompts or fp in seen_fps:
            continue
        seen_ids.add(row_id)
        seen_prompts.add(p_hash)
        seen_fps.add(fp)
        splits[target_split].append(row)

    return splits


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if isinstance(p, bool) or not isinstance(p, (int, float)):
        raise ValueError("p must be a finite float in [0, 1]")
    p_val = float(p)
    if not math.isfinite(p_val) or p_val < 0.0 or p_val > 1.0:
        raise ValueError("p must be a finite float in [0, 1]")
    if not _is_valid_int(G) or G < 1:
        raise ValueError("G must be an int >= 1")
    if G == 1 or p_val == 0.0 or p_val == 1.0:
        return 1.0
    return float((p_val ** G) + ((1.0 - p_val) ** G))


def _validate_passrates(passrates: list[dict]) -> list[dict]:
    if not isinstance(passrates, list):
        raise ValueError("passrates must be a list")
    seen_ids: set[str] = set()
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Each passrate row must be a dict")
        row_id = row.get("id")
        family = row.get("family")
        c = row.get("c")
        if not _is_nonempty_str(row_id):
            raise ValueError("Row id must be a non-empty str")
        if row_id in seen_ids:
            raise ValueError(f"Duplicate id in passrates: {row_id!r}")
        seen_ids.add(row_id)
        if not _is_nonempty_str(family):
            raise ValueError("Row family must be a non-empty str")
        if not _is_valid_int(c) or c < 0 or c > 8:
            raise ValueError(f"Invalid c value: {c!r}")
        if "n" in row:
            row_n = row["n"]
            if not _is_valid_int(row_n) or row_n != 8:
                raise ValueError(f"Row 'n' must be 8 if present, got {row_n!r}")
    return passrates


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if not _is_valid_int(n) or n < 0:
        raise ValueError("n must be a non-negative int")
    if not _is_valid_int(lo) or not _is_valid_int(hi) or not (0 <= lo <= hi <= 8):
        raise ValueError("lo and hi must be ints with 0 <= lo <= hi <= 8")
    if not isinstance(per_family, bool):
        raise ValueError("per_family must be a bool")

    _validate_passrates(passrates)

    if n == 0:
        return []

    eligible = [row for row in passrates if lo <= row["c"] <= hi]
    eligible.sort(key=lambda r: (abs(r["c"] - 4), r["id"]))
    if len(eligible) < n:
        raise ValueError(f"Not enough eligible rows: need {n}, got {len(eligible)}")

    if not per_family:
        return [row["id"] for row in eligible[:n]]

    by_family: dict[str, deque[str]] = {}
    for row in eligible:
        fam = row["family"]
        if fam not in by_family:
            by_family[fam] = deque()
        by_family[fam].append(row["id"])

    family_order = sorted(by_family.keys())
    selected: list[str] = []
    while len(selected) < n:
        progressed = False
        for fam in family_order:
            q = by_family[fam]
            if q:
                selected.append(q.popleft())
                progressed = True
                if len(selected) == n:
                    break
        if not progressed:
            break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    if not _is_valid_int(G) or G < 1:
        raise ValueError("G must be an int >= 1")
    if not isinstance(ids, list):
        raise ValueError("ids must be a list of str")

    _validate_passrates(passrates)
    id_to_c = {row["id"]: row["c"] for row in passrates}

    seen_req: set[str] = set()
    for req_id in ids:
        if not _is_nonempty_str(req_id):
            raise ValueError(f"Invalid id in ids: {req_id!r}")
        if req_id in seen_req:
            raise ValueError(f"Duplicate id in ids: {req_id!r}")
        if req_id not in id_to_c:
            raise ValueError(f"Missing id in passrates: {req_id!r}")
        seen_req.add(req_id)

    if not ids:
        return 0.0

    total = sum(zero_std_prob(id_to_c[req_id] / 8.0, G) for req_id in ids)
    return float(total / len(ids))
