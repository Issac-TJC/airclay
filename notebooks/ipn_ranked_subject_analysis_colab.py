"""Compare the two learned IPN heads from the existing per-subject CSV."""

import csv
from pathlib import Path


SUBJECT_CSV_NAME = "official_52_ranked_boost_by_subject.csv"
SUBJECT_METHODS = ("learned_boost", "ranked_boost")
SUBJECT_METRICS = ("correct_events", "false_events", "false_per_min", "correct_by_500_ms")


def locate_subject_csv(ns):
    if ns.get("RANKED_SUBJECTS_CSV"):
        return Path(ns["RANKED_SUBJECTS_CSV"])
    if ns.get("boost_output"):
        current = Path(ns["boost_output"]) / SUBJECT_CSV_NAME
        if current.is_file():
            return current
    root = Path(ns.get("OUTPUT_ROOT") or "/content/airclay_ipn_full/results")
    matches = list(root.rglob(f"ranked_boost_official52_*/{SUBJECT_CSV_NAME}"))
    if not matches:
        raise FileNotFoundError(
            f"找不到 {SUBJECT_CSV_NAME}。把 RANKED_SUBJECTS_CSV 设为该文件的完整路径。"
        )
    return max(matches, key=lambda path: path.stat().st_mtime_ns)


def read_subject_comparison(path, budget):
    by_subject = {}
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required = {"subject", "method", "validation_budget_per_min", "reference_events", *SUBJECT_METRICS}
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"逐人 CSV 缺少字段 {', '.join(sorted(missing))}")
        for row in reader:
            if row["method"] not in SUBJECT_METHODS or float(row["validation_budget_per_min"]) != budget:
                continue
            methods = by_subject.setdefault(row["subject"], {})
            if row["method"] in methods:
                raise ValueError(f"{row['subject']} 的 {row['method']} 在预算 {budget:g} 下重复")
            methods[row["method"]] = row

    if len(by_subject) != 13:
        raise ValueError(f"预算 {budget:g} 下找到 {len(by_subject)} 人，官方全量结果应有 13 人。")
    comparisons = []
    for subject, methods in by_subject.items():
        if set(methods) != set(SUBJECT_METHODS):
            raise ValueError(f"{subject} 缺少一组对照结果。")
        before, after = (methods[method] for method in SUBJECT_METHODS)
        reference = int(before["reference_events"])
        if int(after["reference_events"]) != reference:
            raise ValueError(f"{subject} 的两个方法使用了不同的标注手势数。")
        comparison = {"subject": subject, "reference_events": reference}
        for metric in SUBJECT_METRICS:
            parse = float if metric == "false_per_min" else int
            old, new = parse(before[metric]), parse(after[metric])
            comparison[f"{metric}_learned"] = old
            comparison[f"{metric}_ranked"] = new
            comparison[f"{metric}_delta"] = new - old
        comparisons.append(comparison)
    return sorted(comparisons, key=lambda row: (-row["correct_events_delta"], row["subject"]))


def subject_comparison_markdown(rows, budget):
    delta = [r["correct_events_delta"] for r in rows]
    improved = [d for d in delta if d > 0]
    declined = [d for d in delta if d < 0]
    total = len(rows)
    gained, lost = sum(improved), -sum(declined)
    count_old = sum(r["correct_events_learned"] for r in rows)
    count_new = sum(r["correct_events_ranked"] for r in rows)
    fp_old = sum(r["false_events_learned"] for r in rows)
    fp_new = sum(r["false_events_ranked"] for r in rows)
    early_old = sum(r["correct_by_500_ms_learned"] for r in rows)
    early_new = sum(r["correct_by_500_ms_ranked"] for r in rows)
    majority = "多数人有提升" if len(improved) > total / 2 else "提升未覆盖多数人"
    no_extra_fp = sum(r["correct_events_delta"] > 0 and r["false_events_delta"] <= 0 for r in rows)
    early_up = sum(r["correct_by_500_ms_delta"] > 0 for r in rows)
    early_down = sum(r["correct_by_500_ms_delta"] < 0 for r in rows)
    references = sum(r["reference_events"] for r in rows)
    lines = [
        f"### 逐人配对比较 · 验证预算 {budget:g} 次/分钟 · {total} 人 · {references} 个手势",
        "",
        f"- 正确触发 **{count_old} → {count_new}（{count_new - count_old:+d}）**。"
        f"{len(improved)} 人增加，{total - len(improved) - len(declined)} 人持平，{len(declined)} 人减少。"
        f"正向增量 {gained} 次，下降合计 {lost} 次。**{majority}**。",
    ]
    if improved:
        leaders = [r for r in rows if r["correct_events_delta"] > 0][:2]
        leader_gain = sum(r["correct_events_delta"] for r in leaders)
        names = "、".join(f"{r['subject']}（+{r['correct_events_delta']}）" for r in leaders)
        one_gain = leaders[0]["correct_events_delta"]
        lines.append(f"- 增益最高的 1 人贡献正向增量的 **{one_gain / gained:.0%}**。"
                     f"增益最高的 {len(leaders)} 人 {names} 合计贡献 **{leader_gain}/{gained}（{leader_gain / gained:.0%}）**。"
                     f"去掉这些人的净增量为 **{sum(delta) - leader_gain:+d}** 次。")
    lines += [
        f"- 总误启动 **{fp_old} → {fp_new}（{fp_new - fp_old:+d}）**。"
        f"有 **{no_extra_fp} 人**正确触发增加且误启动次数未增加。",
        f"- 500 ms 内正确触发 **{early_old} → {early_new}（{early_new - early_old:+d}）**。"
        f"{early_up} 人增加，{early_down} 人减少，{total - early_up - early_down} 人持平。",
        "",
        "每格为原版 → 配对版（变化），按正确触发变化排序。",
        "",
        "| 受试者 | 标注手势 | 正确触发 | 误启动次数 | 误启动/分钟 | 500 ms 内正确 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        cells = []
        for metric in SUBJECT_METRICS:
            old, new, change = (row[f"{metric}_{key}"] for key in ("learned", "ranked", "delta"))
            if metric == "false_per_min":
                cells.append(f"{old:.3f} → {new:.3f} ({change:+.3f})")
            else:
                cells.append(f"{old} → {new} ({change:+d})")
        lines.append(f"| {row['subject']} | {row['reference_events']} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def analyze_ranked_subjects(path, budget=1.0):
    path = Path(path)
    rows = read_subject_comparison(path, budget)
    markdown = subject_comparison_markdown(rows, budget)
    prefix = f"ranked_vs_learned_budget_{budget:g}"
    csv_path = path.parent / f"{prefix}.csv"
    md_path = path.parent / f"{prefix}.md"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    md_path.write_text(markdown, encoding="utf-8")
    from IPython.display import Markdown, display

    print(f"读取 {path}", flush=True)
    display(Markdown(markdown))
    print(f"已保存 {csv_path} 和 {md_path}", flush=True)
    return rows


if __name__ == "__main__":
    ranked_subject_rows = analyze_ranked_subjects(
        locate_subject_csv(globals()), float(globals().get("RANKED_SUBJECT_BUDGET", 1.0))
    )
