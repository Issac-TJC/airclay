"""Run the IPN residual-head comparison in the existing full Colab runtime."""

from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
from torch.nn import functional as F


RESIDUAL_FEATURES = ("current_margin", "recent_minimum", "margin_change", "streak", "flip_rate")
RESIDUAL_LIMIT = 0.25
RESIDUAL_TEMPERATURE = 0.15
RESIDUAL_L2 = 0.01
RESIDUAL_WINDOW_MS = 200
RESIDUAL_STREAK_CAP_MS = 500
RESIDUAL_EARLY_MS = 500
RESIDUAL_BUDGETS = (0.0, 0.5, 1.0, 2.0)
RESIDUAL_PRIMARY_BUDGET = 1.0
RESIDUAL_RULE_WINDOWS = (3, 5, 7)
RESIDUAL_RULE_COEFFICIENTS = (0.0, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.75, 1.0)
RESIDUAL_THRESHOLD_GRID = np.unique(np.r_[np.arange(-50, 251) / 200, .999, .9995, .9999, 1.26])
RESIDUAL_BASELINES = ("margin_only", "normalized_margin_only", "weak_fixed_boost")
RESIDUAL_HEADS = {"pointwise_residual": 1, "causal_residual": len(RESIDUAL_FEATURES)}


def residual_features(item, fps):
    frames, candidate = item["frame"], item["candidate"]
    raw = item["margin"]
    largest = item["clf"].max(axis=1)
    total = 2 * largest - raw
    margin = np.divide(raw, total, out=np.zeros_like(raw), where=total > 1e-8).clip(0, 1)
    index = np.arange(len(frames))
    available = candidate >= 0
    adjacent = np.r_[False, (frames[1:] - frames[:-1] == 1) & available[1:] & available[:-1]]
    same = adjacent & np.r_[False, candidate[1:] == candidate[:-1]]
    run_start = np.maximum.accumulate(np.where(same, 0, index))
    recent_start = np.searchsorted(frames, frames - round(RESIDUAL_WINDOW_MS * fps / 1000))
    start = np.maximum(recent_start, run_start)
    minimum = margin.copy()
    for lag in range(1, round(RESIDUAL_WINDOW_MS * fps / 1000) + 1):
        minimum[lag:] = np.where(index[lag:] - lag >= start[lag:],
                                 np.minimum(minimum[lag:], margin[:-lag]), minimum[lag:])
    streak = np.minimum((frames - frames[run_start]) * (1000 / fps) / RESIDUAL_STREAK_CAP_MS, 1)
    flips = (adjacent & ~same).cumsum()
    pairs = adjacent.cumsum()
    flip_rate = (flips - flips[recent_start]) / np.maximum(pairs - pairs[recent_start], 1)
    history = np.column_stack((margin - .5, minimum - .5, margin - margin[start], streak, flip_rate))
    return margin.astype(np.float32, copy=False), history.astype(np.float32)


def residual_supervision(video, item, features, fps, supervision):
    target, _ = supervision(video, item)
    frames, candidate = item["frame"], item["candidate"]
    valid = candidate >= 0
    edges = sorted({edge for _, start, end in video.events for edge in (start, end + 1)})
    segments = np.searchsorted(edges, frames, side="right")
    sizes = np.bincount(segments, weights=valid, minlength=len(edges) + 1)
    weight = valid / np.maximum(sizes[segments], 1)
    early_correct = np.zeros(len(frames), dtype=bool)
    for label, start, end in video.events:
        early_correct |= ((frames >= start) & (frames <= end) &
                          ((frames - start) * 1000 <= RESIDUAL_EARLY_MS * fps) & (candidate == label))
    margin, history = features
    elapsed_ms = history[:, 3] * RESIDUAL_STREAK_CAP_MS
    hard_negative = valid & (target == 0) & ((margin >= .5) | (elapsed_ms >= 150))
    weight[early_correct | hard_negative] *= 2
    return target, weight.astype(np.float32), early_correct


def residual_score(margin, history, weights, bias):
    linear = history[:, :len(weights)] @ np.asarray(weights, dtype=np.float32) + np.float32(bias)
    return margin + RESIDUAL_LIMIT * np.tanh(linear)


def residual_decode(videos, confidence, decoders, threshold):
    return {v.name: decoders[v.name](confidence[v.name], threshold) for v in videos}


def residual_trials(videos, confidence, decoders, metric):
    return [{"threshold": float(t), **metric(videos, residual_decode(videos, confidence, decoders, t))}
            for t in RESIDUAL_THRESHOLD_GRID]


def residual_operating_key(row):
    delay = float("inf") if row["median_ms"] is None else row["median_ms"]
    return (-row["correct_by_500_ms"], -row["correct_events"], row["false_events"], delay, -row["threshold"])


def residual_pick(trials, budget):
    return min((row for row in trials if row["false_per_min"] <= budget), key=residual_operating_key)


def fit_residual(videos, features, targets, dim, anchor, epochs, name):
    margin = torch.from_numpy(np.concatenate([features[v.name][0] for v in videos]))
    design = torch.from_numpy(np.concatenate([features[v.name][1][:, :dim] for v in videos]))
    target = torch.from_numpy(np.concatenate([targets[v.name][0] for v in videos]))
    weight = torch.from_numpy(np.concatenate([targets[v.name][1] for v in videos]))
    available = weight > 0
    margin, design, target, weight = (x[available] for x in (margin, design, target, weight))
    for label in (0, 1):
        mask = target == label
        mass = weight[mask].sum().item()
        if not mass:
            raise ValueError("Residual fitting needs valid correct and incorrect candidates.")
        weight[mask] /= 2 * mass
    weights = torch.zeros(dim, requires_grad=True)
    bias = torch.zeros((), requires_grad=True)
    optimizer = torch.optim.Adam((weights, bias), lr=.05)
    history = []
    for epoch in range(epochs + 1):
        logit = (margin + RESIDUAL_LIMIT * (design @ weights + bias).tanh() - anchor) / RESIDUAL_TEMPERATURE
        bce = (F.binary_cross_entropy_with_logits(logit, target, reduction="none") * weight).sum()
        penalty = RESIDUAL_L2 * (weights.square().sum() + bias.square())
        loss = bce + penalty
        history.append({"epoch": epoch, "loss": loss.item(), "weighted_bce": bce.item(), "l2": penalty.item()})
        if epoch % 10 == 0 or epoch == epochs:
            print(f"[fit] {name} {epoch:03d}/{epochs} | loss {loss.item():.5f} | "
                  f"BCE {bce.item():.5f} | L2 {penalty.item():.5f}", flush=True)
        if epoch < epochs:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return {"bias": bias.item(), "weights": weights.tolist(),
            "features": list(RESIDUAL_FEATURES[:dim]), "parameter_count": dim + 1}, history


def calibrate_residual_rule(videos, items, decoders, ns):
    best = None
    metric = ns["match_events"]
    for window in RESIDUAL_RULE_WINDOWS:
        margin = {v.name: items[v.name]["margin"] for v in videos}
        bonus = {v.name: ns["persistence"](items[v.name], window) - margin[v.name] for v in videos}
        for coefficient in RESIDUAL_RULE_COEFFICIENTS:
            scores = {v.name: margin[v.name] + coefficient * bonus[v.name] for v in videos}
            trials = residual_trials(videos, scores, decoders, metric)
            pick = residual_pick(trials, RESIDUAL_PRIMARY_BUDGET)
            key = (*residual_operating_key(pick), coefficient, window)
            if best is None or key < best[0]:
                best = key, window, coefficient, trials
    return best[1:]


def residual_confidence(videos, items, features, heads, window, coefficient, persistence):
    confidence = {method: {} for method in (*RESIDUAL_BASELINES, *heads)}
    for v in videos:
        name = v.name
        item = items[name]
        margin, design = features[name]
        raw = item["margin"]
        confidence["margin_only"][name] = raw
        confidence["normalized_margin_only"][name] = margin
        confidence["weak_fixed_boost"][name] = raw + coefficient * (persistence(item, window) - raw)
        for method, head in heads.items():
            confidence[method][name] = residual_score(margin, design, head["weights"], head["bias"])
    return confidence


def residual_splits(ns):
    registry = ns["registry"]
    dev = registry["development_profiles"]["expanded"]
    split = {"fit": [*dev["train"], *dev["check"]], "calibration": dev["val"], "test": registry["official_test"]}
    if len(split["test"]) != 52 or len(set(split["test"])) != 52:
        raise ValueError("Expected all 52 distinct official IPN test clips.")
    people = [{ns["video_for"](name).subject for name in names} for names in split.values()]
    if len(people[2]) != 13 or any(a & b for i, a in enumerate(people) for b in people[i + 1:]):
        raise ValueError("Expected disjoint fit, calibration and test participants, with 13 official test subjects.")
    embedded = set(ns["cache"].namelist())
    missing = {role: [name for name in names if f"scores/{name}.npz" not in embedded
                      and not (Path(ns["SCORE_DIR"]) / f"{name}.npz").is_file()]
               for role, names in split.items()}
    missing = {role: names for role, names in missing.items() if names}
    if missing:
        details = "\n".join(f"{role} ({len(names)}): {', '.join(names)}" for role, names in missing.items())
        raise FileNotFoundError(f"Missing frozen RGB scores in {ns['SCORE_DIR']}:\n{details}")
    return split, [sorted(group) for group in people]


def run_ipn_residual_experiment(ns, epochs=80):
    required = ("registry", "cache", "SCORE_DIR", "FPS", "video_for", "load_video_item",
                "persistence", "make_decoder", "supervision", "match_events", "score_events",
                "official", "report", "write_csv", "write_json")
    missing = [name for name in required if name not in ns]
    if missing:
        raise RuntimeError("Run this in the original IPN full-comparison runtime. Missing: " + ", ".join(missing))
    if epochs < 1:
        raise ValueError("epochs must be positive")
    split, people = residual_splits(ns)
    fps = ns["FPS"]
    paths = Path(ns["SCORE_DIR"])
    fit, cal = ([ns["video_for"](name) for name in split[role]] for role in ("fit", "calibration"))
    print(f"[cache] fit {len(fit)} videos/{len(people[0])} people | "
          f"calibration {len(cal)}/{len(people[1])} | test 52/13", flush=True)
    items = {v.name: ns["load_video_item"](v, paths) for v in fit + cal}
    features = {name: residual_features(item, fps) for name, item in items.items()}
    targets = {v.name: residual_supervision(v, items[v.name], features[v.name], fps, ns["supervision"])
               for v in fit}
    decoders = {name: ns["make_decoder"](item) for name, item in items.items()}
    metric = ns["match_events"]
    margin = {v.name: features[v.name][0] for v in fit}
    anchor_trials = residual_trials(fit, margin, decoders, metric)
    anchor = float(np.clip(residual_pick(anchor_trials, RESIDUAL_PRIMARY_BUDGET)["threshold"], .1, .9))
    heads, training = {}, {}
    for name, dim in RESIDUAL_HEADS.items():
        heads[name], training[name] = fit_residual(fit, features, targets, dim, anchor, epochs, name)

    print("[cal] selecting the weak boost and one threshold per method and budget", flush=True)
    window, coefficient, rule_trials = calibrate_residual_rule(cal, items, decoders, ns)
    confidence = residual_confidence(cal, items, features, heads, window, coefficient, ns["persistence"])
    picks = {}
    for method, values in confidence.items():
        trials = rule_trials if method == "weak_fixed_boost" else residual_trials(cal, values, decoders, metric)
        picks[method] = {str(budget): residual_pick(trials, budget) for budget in RESIDUAL_BUDGETS}

    parent = Path(ns.get("run_dir") or ns.get("OUTPUT_ROOT") or paths.parent)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    output = parent / f"ipn_residual_{stamp}_{uuid4().hex[:6]}"
    output.mkdir(parents=True)
    lock_path = output / "lock.json"
    ns["write_json"](lock_path, {
        "score_signature": ns["registry"]["signature"], "split": split,
        "subjects": dict(zip(split, people)), "heads": heads, "fps": fps,
        "budgets": list(RESIDUAL_BUDGETS), "primary_budget": RESIDUAL_PRIMARY_BUDGET,
        "weak_fixed_window": window, "weak_fixed_coefficient": coefficient,
        "validation_picks": picks, "train_anchor": anchor, "temperature": RESIDUAL_TEMPERATURE,
        "residual_limit": RESIDUAL_LIMIT, "l2": RESIDUAL_L2, "epochs": epochs,
        "history_window_ms": RESIDUAL_WINDOW_MS, "streak_cap_ms": RESIDUAL_STREAK_CAP_MS,
        "early_ms": RESIDUAL_EARLY_MS,
        "selection_order": ["correct_by_500_ms", "correct_events", "false_events", "median_ms"],
    })
    ns["write_json"](output / "training.json", training)
    print(f"[lock] {lock_path}", flush=True)

    lock = json.loads(lock_path.read_text())
    if lock["score_signature"] != ns["registry"]["signature"]:
        raise ValueError("The frozen RGB cache signature differs from the saved lock.")
    test = [ns["video_for"](name) for name in lock["split"]["test"]]
    test_items = {v.name: ns["load_video_item"](v, paths) for v in test}
    test_features = {name: residual_features(item, fps) for name, item in test_items.items()}
    test_decoders = {name: ns["make_decoder"](item) for name, item in test_items.items()}
    test_scores = residual_confidence(test, test_items, test_features, lock["heads"],
                                      lock["weak_fixed_window"], lock["weak_fixed_coefficient"], ns["persistence"])
    reference = {v.name: ns["official"](test_items[v.name]) for v in test}
    emitted = {"official_rgb": reference}
    rows = [{"method": "official_rgb", "validation_budget_per_min": None, "threshold": None,
             **ns["score_events"](test, reference)}]
    for budget in lock["budgets"]:
        for method, scores in test_scores.items():
            threshold = lock["validation_picks"][method][str(budget)]["threshold"]
            events = residual_decode(test, scores, test_decoders, threshold)
            emitted[f"{method}/budget_{budget:g}"] = events
            rows.append({"method": method, "validation_budget_per_min": budget, "threshold": threshold,
                         **ns["score_events"](test, events)})
    ns["report"](output, "official_52_residual", test, test_items, rows, emitted)

    diagnostics = []
    primary = str(lock["primary_budget"])
    threshold = lock["validation_picks"]["causal_residual"][primary]["threshold"]
    for v in test:
        item = test_items[v.name]
        target, weight, early = residual_supervision(v, item, test_features[v.name], fps, ns["supervision"])
        base = test_features[v.name][0]
        adjusted = test_scores["causal_residual"][v.name]
        valid = weight > 0
        for category, mask in (("early_correct", early), ("late_correct", (target == 1) & ~early),
                               ("incorrect", valid & (target == 0))):
            if mask.any():
                before, after = base[mask], adjusted[mask]
                diagnostics.append({
                    "subject": v.subject, "video": v.name, "category": category, "frames": int(mask.sum()),
                    "mean_score_correction": float((after - before).mean()),
                    "frames_promoted_at_fixed_threshold": int(((before < threshold) & (after >= threshold)).sum()),
                    "frames_suppressed_at_fixed_threshold": int(((before >= threshold) & (after < threshold)).sum()),
                })
    if diagnostics:
        ns["write_csv"](output / "residual_diagnostics.csv", diagnostics)
    print(f"[head] {dict(zip(RESIDUAL_FEATURES, lock['heads']['causal_residual']['weights']))}", flush=True)
    print(f"Saved {output}", flush=True)
    return output, rows


if __name__ == "__main__":
    residual_output, residual_rows = run_ipn_residual_experiment(globals())
