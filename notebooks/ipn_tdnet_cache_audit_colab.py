"""Audit the saved TD-Net scores and add a calibrated no-boost control."""

from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch


TD_AUDIT_METHODS = ("tdnet_margin_only", "weak_fixed_boost", "learned_boost", "ranked_boost")
TD_AUDIT_COVERAGE = ("correct_class", "active_correct_class", "positive_bonus_correct_class")


def td_audit_source(ns, work):
    if ns.get("TDNET_AUDIT_RUN_DIR"):
        source = Path(ns["TDNET_AUDIT_RUN_DIR"])
    elif ns.get("td_ranked_output"):
        source = Path(ns["td_ranked_output"])
    else:
        parent = Path(ns.get("OUTPUT_ROOT") or work / "results")
        candidates = [p for p in parent.rglob("tdnet_ranked_*/lock.json")
                      if p.with_name("heads.pt").is_file()]
        if not candidates:
            raise FileNotFoundError("找不到 TD-Net 运行结果。把 TDNET_AUDIT_RUN_DIR 设为含 lock.json 的目录。")
        source = max(candidates, key=lambda p: p.stat().st_mtime_ns).parent
    return source


def td_audit_cases(videos, items, inputs, fps):
    rows = []
    for v in videos:
        item = items[v.name]
        timeline = item["frame"]
        best_label = item["clf"].argmax(axis=1)
        active = item["candidate"] >= 0
        eligible = inputs[v.name][2] > 0
        for label, first, last in v.events:
            lo, hi = np.searchsorted(timeline, (first, last + 1))
            before_500 = (timeline[lo:hi] - first) * 1000 <= 500 * fps
            correct = best_label[lo:hi] == label
            masks = dict(zip(TD_AUDIT_COVERAGE, (correct, correct & active[lo:hi], correct & eligible[lo:hi])))
            rows.append({
                "subject": v.subject, "video": v.name, "label": label,
                "gesture_group": "pointing" if label < 2 else "non_pointing",
                "cached_frames": int(hi - lo), "active_frames": int(active[lo:hi].sum()),
                **{key: bool(mask.any()) for key, mask in masks.items()},
                **{f"{key}_by_500_ms": bool((mask & before_500).any()) for key, mask in masks.items()},
            })
    return rows


def td_audit_coverage(role, cases):
    result = []
    for group in ("all", "pointing", "non_pointing"):
        subset = cases if group == "all" else [row for row in cases if row["gesture_group"] == group]
        cached_frames = sum(row["cached_frames"] for row in subset)
        result.append({"split": role, "gesture_group": group, "reference_events": len(subset),
                       "events_with_cached_frames": sum(row["cached_frames"] > 0 for row in subset),
                       "idle_fraction_in_annotated_cached_frames": (
                           1 - sum(row["active_frames"] for row in subset) / cached_frames if cached_frames else None),
                       **{column: sum(row[column] for row in subset)
                          for key in TD_AUDIT_COVERAGE for column in (key, f"{key}_by_500_ms")}})
    return result


def td_audit_confidence(ns, videos, items, heads, window, coefficient):
    inputs = {v.name: ns["boost_inputs"](items[v.name], window) for v in videos}
    scores = {method: {} for method in TD_AUDIT_METHODS}
    for v in videos:
        prepared = inputs[v.name]
        _, margin, bonus, _ = prepared
        scores["tdnet_margin_only"][v.name] = margin
        scores["weak_fixed_boost"][v.name] = margin + coefficient * bonus
        for method, head in heads.items():
            scores[method][v.name] = ns["gate_scores"](head, prepared)[0]
    return inputs, scores


def td_audit_crossings(videos, items, scores, threshold, fps):
    any_crossing = early_crossing = 0
    for v in videos:
        timeline = items[v.name]["frame"]
        candidate = items[v.name]["candidate"]
        above = scores[v.name] >= threshold
        for label, first, last in v.events:
            lo, hi = np.searchsorted(timeline, (first, last + 1))
            correct = (candidate[lo:hi] == label) & above[lo:hi]
            any_crossing += int(correct.any())
            early_crossing += int((correct & ((timeline[lo:hi] - first) * 1000 <= 500 * fps)).any())
    return any_crossing, early_crossing


def run_tdnet_cache_audit(ns):
    required = ("WORK", "registry", "FPS", "video_for", "td_ranked_score", "BoostGate", "boost_inputs",
                "gate_scores", "make_decoder", "match_events", "score_events", "report", "write_csv",
                "write_json", "threshold_trials", "best_under", "events_for")
    missing = [name for name in required if name not in ns]
    if missing:
        raise RuntimeError("请在刚跑完 TD-Net 第 5 节的 Colab runtime 执行。缺少 " + ", ".join(missing))
    work = Path(ns["WORK"])
    source = td_audit_source(ns, work)
    lock_file = source / "lock.json"
    lock = json.loads(lock_file.read_text())
    registry = ns["registry"]
    if lock["rgb_signature"] != registry["signature"] or lock["split"]["test"] != registry["official_test"]:
        raise ValueError("该次运行与当前 IPN 数据版本或官方测试划分不一致。")
    split = {role: [ns["video_for"](name) for name in lock["split"][role]] for role in ("train", "val", "test")}
    if len(split["test"]) != 52 or len({v.subject for v in split["test"]}) != 13:
        raise ValueError("请使用完整的 52 段、13 位受试者的 TD-Net 运行。")
    key = sha256(json.dumps([registry["signature"], lock["classifier"]], sort_keys=True).encode()).hexdigest()[:16]
    score_dir = work / "tdnet_ranked_cache" / key / f"scores_aligned_v1_{lock['classifier_sha256'][:16]}"
    missing = [v.name for group in split.values() for v in group if not (score_dir / f"{v.name}.npz").is_file()]
    if missing:
        raise FileNotFoundError(f"缺少 {len(missing)} 段 TD-Net 分数缓存，路径 {score_dir}。"
                                f"例如 {', '.join(missing[:5])}。")
    weights = source / "heads.pt"
    if sha256(weights.read_bytes()).hexdigest() != lock["heads_sha256"]:
        raise ValueError("heads.pt 与原运行锁定的权重哈希不一致。")
    saved = torch.load(weights, map_location="cpu", weights_only=True)
    heads = {}
    for method in ("learned_boost", "ranked_boost"):
        head = ns["BoostGate"]()
        head.load_state_dict(saved[method])
        heads[method] = head.eval()

    print(f"[audit] 冻结的 TD-Net 分数 {score_dir}", flush=True)
    print(f"[audit] 已保存的 TD-Net 头和阈值 {source}", flush=True)
    fps, window, coefficient = ns["FPS"], lock["window"], lock["weak_alpha"]
    val = split["val"]
    val_items = {v.name: ns["td_ranked_score"](ns, v, score_dir, None, None, None) for v in val}
    val_inputs, val_scores = td_audit_confidence(ns, val, val_items, heads, window, coefficient)
    val_decoders = {v.name: ns["make_decoder"](val_items[v.name]) for v in val}
    baseline_trials = ns["threshold_trials"](val, val_scores["tdnet_margin_only"], val_decoders, ns["match_events"])
    picks = {"tdnet_margin_only": {str(b): ns["best_under"](baseline_trials, b) for b in lock["budgets"]},
             **{m: lock["validation_picks"][m] for m in TD_AUDIT_METHODS[1:]}}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    output = source / f"cache_audit_{stamp}_{uuid4().hex[:6]}"
    output.mkdir()
    ns["write_json"](output / "audit_lock.json", {"source_lock": str(lock_file), "score_dir": str(score_dir),
                                                "validation_picks": picks})

    test = split["test"]
    test_items = {v.name: ns["td_ranked_score"](ns, v, score_dir, None, None, None) for v in test}
    test_inputs, test_scores = td_audit_confidence(ns, test, test_items, heads, window, coefficient)
    test_decoders = {v.name: ns["make_decoder"](test_items[v.name]) for v in test}
    rows, emitted, stages = [], {}, []
    for budget in lock["budgets"]:
        for method in TD_AUDIT_METHODS:
            pick = picks[method][str(budget)]
            threshold = pick["threshold"]
            events = ns["events_for"](test, test_scores[method], test_decoders, threshold)
            emitted[f"{method}/budget_{budget:g}"] = events
            metrics = ns["score_events"](test, events)
            rows.append({"method": method, "validation_budget_per_min": budget,
                         "threshold": threshold, **metrics})
            through, early_through = td_audit_crossings(test, test_items, test_scores[method], threshold, fps)
            stages.append({"method": method, "validation_budget_per_min": budget, "threshold": threshold,
                           "val_false_per_min": pick["false_per_min"], "val_correct_events": pick["correct_events"],
                           "test_threshold_crossed": through, "test_correct_events": metrics["correct_events"],
                           "test_threshold_crossed_by_500_ms": early_through,
                           "test_correct_by_500_ms": metrics["correct_by_500_ms"]})
    ns["report"](output, "tdnet_official52_no_boost_ablation", test, test_items, rows, emitted)

    train = split["train"]
    train_items = {v.name: ns["td_ranked_score"](ns, v, score_dir, None, None, None) for v in train}
    train_inputs = {v.name: ns["boost_inputs"](train_items[v.name], window) for v in train}
    coverage = []
    for role, items, inputs in (("train", train_items, train_inputs), ("val", val_items, val_inputs),
                                ("test", test_items, test_inputs)):
        cases = td_audit_cases(split[role], items, inputs, fps)
        coverage.extend(td_audit_coverage(role, cases))
    ns["write_csv"](output / "candidate_coverage.csv", coverage)
    ns["write_csv"](output / "threshold_stages.csv", stages)
    argmax_events = ns["events_for"](test, test_scores["tdnet_margin_only"], test_decoders, 0.0)
    argmax = ns["score_events"](test, argmax_events)
    ns["write_json"](output / "tdnet_argmax_without_extra_threshold.json", argmax)

    from IPython.display import Markdown, display

    lines = ["### TD-Net 候选与启动诊断", "",
             "斜线前是动作区间内曾出现的次数，斜线后是起点后 500 ms 内曾出现的次数。", "",
             "| 划分 | 手势组 | 标注动作 | 正确类别（忽略 idle） | 通过 idle 门控 | 有正加分机会 | 动作帧判 idle |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for row in coverage:
        if row["split"] != "test" and row["gesture_group"] != "all":
            continue
        cells = [f"{row[key]} / {row[f'{key}_by_500_ms']}" for key in TD_AUDIT_COVERAGE]
        idle = row["idle_fraction_in_annotated_cached_frames"]
        cells.append(f"{idle:.1%}" if idle is not None else "—")
        lines.append(f"| {row['split']} | {row['gesture_group']} | {row['reference_events']} | "
                     + " | ".join(cells) + " |")
    lines += ["", "下表使用验证预算 1 次/分钟。过阈值计数在去重前计算。", "",
              "| 方法 | 阈值 | 验证实测误启动/分 | 验证命中 | 测试过阈值 → 触发 | 500 ms 内过阈值 → 触发 |",
              "|---|---:|---:|---:|---:|---:|"]
    for r in stages:
        if float(r["validation_budget_per_min"]) == 1:
            lines.append(f"| {r['method']} | {r['threshold']:.4f} | {r['val_false_per_min']:.2f} | "
                         f"{r['val_correct_events']} | {r['test_threshold_crossed']} → {r['test_correct_events']} | "
                         f"{r['test_threshold_crossed_by_500_ms']} → {r['test_correct_by_500_ms']} |")
    lines += ["", f"原始 TD-Net argmax，使用同一个去重器且不加额外阈值，"
                  f"正确 {argmax['correct_events']}/{argmax['reference_events']}，"
                  f"误启动 {argmax['false_per_min']:.2f} 次/分钟，LA {argmax['levenshtein_accuracy']:.1%}。"]
    text = "\n".join(lines) + "\n"
    (output / "tdnet_diagnostics.md").write_text(text, encoding="utf-8")
    display(Markdown(text))
    print(f"[audit] Saved {output}", flush=True)
    return output, rows


if __name__ == "__main__":
    tdnet_audit_output, tdnet_audit_rows = run_tdnet_cache_audit(globals())
