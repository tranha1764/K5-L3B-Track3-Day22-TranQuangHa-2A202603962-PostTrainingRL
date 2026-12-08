"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
import math
import random


def _is_int(value) -> bool:
    """Kiểm tra kiểu int thuần, loại trừ bool."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value) -> bool:
    """Kiểm tra số thực hữu hạn (int/float), loại trừ bool, NaN và Inf."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_nonempty_str(value) -> bool:
    """Kiểm tra chuỗi khác rỗng (không chấp nhận chuỗi chỉ chứa khoảng trắng)."""
    return isinstance(value, str) and bool(value.strip())


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not (_is_int(n) and _is_int(c) and _is_int(k)):
        raise ValueError("n, c, k phải là số nguyên (không nhận bool).")
    if not (1 <= k <= n) or not (0 <= c <= n):
        raise ValueError("Yêu cầu 1 <= k <= n và 0 <= c <= n.")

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
        raise ValueError("a, b và families phải là dict.")
    if not _is_int(iters) or iters < 1:
        raise ValueError("iters phải là số nguyên dương.")
    if not _is_int(seed):
        raise ValueError("seed phải là số nguyên.")

    keys = set(a.keys())
    if not keys or keys != set(b.keys()) or keys != set(families.keys()):
        raise ValueError("a, b và families phải có cùng tập ID và không rỗng.")

    # Gom delta theo từng họ bài và kiểm tra hợp lệ từng khóa/giá trị.
    by_family: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for task_id in keys:
        if not _is_nonempty_str(task_id):
            raise ValueError("Mọi ID phải là str khác rỗng.")
        val_a = a[task_id]
        val_b = b[task_id]
        family = families[task_id]
        if not (_is_finite_number(val_a) and _is_finite_number(val_b)):
            raise ValueError(f"Giá trị của ID {task_id!r} phải là số thực hữu hạn.")
        if not _is_nonempty_str(family):
            raise ValueError(f"Tên họ của ID {task_id!r} phải là str khác rỗng.")
        by_family[family].append((task_id, float(val_a) - float(val_b)))

    # Sắp xếp cố định theo tên họ và ID để kết quả bất biến với thứ tự dict đầu vào.
    strata: list[list[float]] = []
    all_deltas: list[float] = []
    for family in sorted(by_family):
        ordered_pairs = sorted(by_family[family], key=lambda item: item[0])
        fam_deltas = [delta for _, delta in ordered_pairs]
        strata.append(fam_deltas)
        all_deltas.extend(fam_deltas)

    total_n = len(all_deltas)
    point_estimate = sum(all_deltas) / total_n

    # Paired bootstrap phân tầng: mỗi họ kích thước m rút m lần có hoàn lại bằng randrange(m).
    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        round_sum = 0.0
        for fam_deltas in strata:
            m = len(fam_deltas)
            for _ in range(m):
                round_sum += fam_deltas[rng.randrange(m)]
        boot_means.append(round_sum / total_n)

    boot_means.sort()
    lo_idx = math.ceil(0.025 * iters) - 1
    hi_idx = math.ceil(0.975 * iters) - 1
    return (float(point_estimate), float(boot_means[lo_idx]), float(boot_means[hi_idx]))


def _compute_group_metrics(task_stats: list[tuple[int, int, int]],
                           group_rows: list[dict],
                           k_values: tuple[int, ...]) -> dict[str, float]:
    """Tính các chỉ số tổng hợp cho một checkpoint hoặc một họ bài."""
    num_tasks = len(task_stats)
    num_rows = len(group_rows)

    summary: dict[str, float] = {}
    for k in k_values:
        summary[f"pass_at_{k}"] = float(
            sum(pass_at_k(n_norm, c_norm, k) for n_norm, c_norm, _ in task_stats) / num_tasks
        )
    summary["greedy_accuracy"] = float(
        sum(greedy_corr for _, _, greedy_corr in task_stats) / num_tasks
    )
    summary["format_rate"] = float(
        sum(1.0 if row["formatted"] else 0.0 for row in group_rows) / num_rows
    )
    summary["truncation_rate"] = float(
        sum(1.0 if row["truncated"] else 0.0 for row in group_rows) / num_rows
    )
    summary["mean_length"] = float(
        sum(row["length"] for row in group_rows) / num_rows
    )
    return summary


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
        raise ValueError("rows phải là list các dict.")
    if not isinstance(k_list, (tuple, list)):
        raise ValueError("k_list phải là tuple hoặc list các số nguyên dương.")

    k_values: list[int] = []
    seen_k: set[int] = set()
    for k in k_list:
        if not _is_int(k) or k < 1 or k in seen_k:
            raise ValueError("k_list phải gồm các số nguyên dương duy nhất.")
        seen_k.add(k)
        k_values.append(k)
    k_tuple = tuple(k_values)

    if not rows:
        return {}

    # Bước 1: Kiểm tra schema từng dòng và gom theo (checkpoint, id).
    rows_by_ckpt: dict[str, list[dict]] = defaultdict(list)
    rows_by_ckpt_fam: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    pair_records: dict[tuple[str, str], dict] = {}

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi phần tử trong rows phải là dict.")

        ckpt = row.get("checkpoint")
        family = row.get("family")
        task_id = row.get("id")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")

        if not (_is_nonempty_str(ckpt) and _is_nonempty_str(family) and _is_nonempty_str(task_id)):
            raise ValueError("checkpoint, family và id phải là str khác rỗng.")
        if not (_is_int(sample_idx) and sample_idx >= 0):
            raise ValueError("sample_idx phải là int không âm.")
        if not (isinstance(greedy, bool) and isinstance(formatted, bool) and isinstance(truncated, bool)):
            raise ValueError("greedy, formatted và truncated phải là bool.")
        if not (_is_int(correct) and correct in (0, 1)):
            raise ValueError("correct phải là int 0 hoặc 1.")
        if not (_is_int(length) and length >= 0):
            raise ValueError("length phải là int không âm.")

        pair_key = (ckpt, task_id)
        entry = pair_records.get(pair_key)
        if entry is None:
            entry = {
                "family": family,
                "sample_indices": set(),
                "normal_total": 0,
                "normal_correct": 0,
                "greedy_count": 0,
                "greedy_correct": 0,
            }
            pair_records[pair_key] = entry
        elif entry["family"] != family:
            raise ValueError(f"Cặp ({ckpt!r}, {task_id!r}) có nhiều hơn một họ bài.")

        if sample_idx in entry["sample_indices"]:
            raise ValueError(f"Trùng sample_idx={sample_idx} ở cặp ({ckpt!r}, {task_id!r}).")
        entry["sample_indices"].add(sample_idx)

        if greedy:
            entry["greedy_count"] += 1
            entry["greedy_correct"] = correct
        else:
            entry["normal_total"] += 1
            entry["normal_correct"] += correct

        rows_by_ckpt[ckpt].append(row)
        rows_by_ckpt_fam[ckpt][family].append(row)

    # Bước 2: Kiểm tra ràng buộc số mẫu thường, đúng 1 mẫu greedy, và k <= số mẫu thường.
    max_k = max(k_tuple) if k_tuple else 0
    stats_by_ckpt: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
    stats_by_ckpt_fam: dict[str, dict[str, list[tuple[int, int, int]]]] = defaultdict(
        lambda: defaultdict(list)
    )

    for (ckpt, task_id), entry in pair_records.items():
        if entry["normal_total"] < 1:
            raise ValueError(f"Cặp ({ckpt!r}, {task_id!r}) phải có ít nhất một mẫu thường.")
        if entry["greedy_count"] != 1:
            raise ValueError(f"Cặp ({ckpt!r}, {task_id!r}) phải có đúng một mẫu greedy.")
        if max_k > entry["normal_total"]:
            raise ValueError(f"k={max_k} vượt quá số mẫu thường ({entry['normal_total']}) của ({ckpt!r}, {task_id!r}).")

        stat = (entry["normal_total"], entry["normal_correct"], entry["greedy_correct"])
        stats_by_ckpt[ckpt].append(stat)
        stats_by_ckpt_fam[ckpt][entry["family"]].append(stat)

    # Bước 3: Gộp kết quả theo thứ tự tên checkpoint và thứ tự tên họ.
    result: dict[str, dict] = {}
    for ckpt in sorted(rows_by_ckpt):
        ckpt_summary = _compute_group_metrics(stats_by_ckpt[ckpt], rows_by_ckpt[ckpt], k_tuple)
        ckpt_summary["by_family"] = {
            family: _compute_group_metrics(
                stats_by_ckpt_fam[ckpt][family],
                rows_by_ckpt_fam[ckpt][family],
                k_tuple,
            )
            for family in sorted(rows_by_ckpt_fam[ckpt])
        }
        result[ckpt] = ckpt_summary

    return result
