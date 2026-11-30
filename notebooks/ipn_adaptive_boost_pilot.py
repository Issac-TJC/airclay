"""Colab continuation for the AirClay IPN full-comparison notebook."""

from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


BOOST_METHODS = ("margin_only", "fixed_boost", "weak_fixed_boost", "learned_boost")
BOOST_BUDGETS = (0.0, 0.5, 1.0, 2.0)
BOOST_PRIMARY_BUDGET = 1.0
BOOST_WINDOWS = (3, 5, 7)
BOOST_CALIBRATION_SUBJECTS = 2
BOOST_STATIC_COEFFICIENTS = (0.0, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.75, 1.0)
BOOST_GRID = np.r_[np.arange(0, 900, 5) / 1000, np.arange(900, 1000, 2) / 1000, .999, .9995, .9999, 1.01]
PRETRAINED_METHODS = (*BOOST_METHODS[:-1], "pretrained_bonus")
BONUS_FEATURES = ("minimum_margin", "margin_change", "detector_confidence", "recent_flip_rate")
BONUS_DECAY_FRAMES = 15  # 500 ms at the IPN score rate
BONUS_TEMPERATURE = 0.05
BONUS_VERSION = 1
RANKED_BOOST_METHOD = "ranked_boost"
BOOST_PAIR_BIN_WIDTHS = (0.10, 0.10, 0.10, 0.15)
BOOST_PAIR_MARGIN = 0.10
BOOST_PAIR_LOSS_WEIGHT = 0.50
BOOST_PAIR_MAX_PER_BIN = 256


class BoostGate(nn.Module):
    """Scale the existing rule's bonus using only the current and past scores."""

    def __init__(self):
        super().__init__()
        self.coefficient = nn.Sequential(nn.Linear(7, 8), nn.ReLU(), nn.Linear(8, 1))

    def forward(self, features, margin, bonus):
        alpha = self.coefficient(features).squeeze(-1).sigmoid()
        return margin + alpha * bonus, alpha


def boost_inputs(item, steps):
    margin = item["margin"].astype(np.float32, copy=False)
    candidate = item["candidate"]
    features = np.zeros((len(margin), 7), dtype=np.float32)
    bonus = np.zeros_like(margin)
    valid = np.zeros(len(margin), dtype=bool)
    if len(margin) >= steps:
        candidates = np.lib.stride_tricks.sliding_window_view(candidate, steps)
        history = np.lib.stride_tricks.sliding_window_view(margin, steps)
        last = history[:, -1]
        minimum = history.min(axis=1)
        stable = (candidates[:, -1] >= 0) & (candidates == candidates[:, -1:]).all(axis=1)
        valid[steps - 1:] = stable
        fixed = minimum + 0.6 * (1 - minimum)
        bonus[steps - 1:] = np.where(stable, (fixed - last).clip(min=0), 0)
        current = item["features"][steps - 1:]
        features[steps - 1:] = np.column_stack(
            (last, minimum, history.mean(axis=1), last - history[:, 0],
             current[:, 2], current[:, 0], current[:, 4])
        )
    return features, margin, bonus, valid


def boost_examples(video, item, inputs, supervision):
    features, margin, bonus, _ = inputs
    target, weight = supervision(video, item)
    eligible = (bonus > 0) & (weight > 0)
    return np.column_stack((features, margin, bonus, target, weight))[eligible], eligible


def matched_boost_pairs(values, seed):
    """Pair opposite labels in the same margin-history bin and consistency window."""
    groups = {}
    # Current, minimum, mean, and change in margin. The first two also fix
    # the bonus cap up to the matching tolerance.
    bins = np.floor(values[:, :4] / np.asarray(BOOST_PAIR_BIN_WIDTHS)).astype(np.int64)
    for i, (key, label) in enumerate(zip(map(tuple, bins), values[:, 9])):
        positive, negative = groups.setdefault(key, ([], []))
        (positive if label == 1 else negative).append(i)
    rng = np.random.default_rng(seed)
    pairs = []
    for positive, negative in groups.values():
        count = min(len(positive), len(negative), BOOST_PAIR_MAX_PER_BIN)
        if count:
            pairs.append(np.column_stack((rng.choice(positive, count, replace=False),
                                          rng.choice(negative, count, replace=False))))
    return np.concatenate(pairs) if pairs else np.empty((0, 2), dtype=np.int64)


def fit_boost_gate(videos, items, inputs, supervision, seed, epochs, *, ranked=False):
    values = np.concatenate([boost_examples(v, items[v.name], inputs[v.name], supervision)[0] for v in videos])
    if not len(values) or len(np.unique(values[:, 9])) < 2:
        raise ValueError("Head fitting needs both correct and incorrect candidates eligible for a bonus.")
    examples = torch.from_numpy(values.astype(np.float32, copy=False))
    if ranked:
        pairs = torch.from_numpy(matched_boost_pairs(values, seed))
        if not len(pairs):
            raise ValueError("No matched correct/incorrect pairs in the training score caches.")
        pair_rng = torch.Generator().manual_seed(seed)
        print(f"[rank] matched {len(pairs):,} training pairs from {len(values):,} eligible frames", flush=True)
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    model = BoostGate()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    history = []
    for epoch in range(1, epochs + 1):
        batches = torch.randperm(len(examples), generator=rng).split(512)
        loss_total = 0.0
        bce_total = pair_total = gap_total = 0.0
        for ids in batches:
            batch = examples[ids]
            score, _ = model(batch[:, :7], batch[:, 7], batch[:, 8])
            error = F.binary_cross_entropy(score.clamp(1e-6, 1 - 1e-6), batch[:, 9], reduction="none")
            bce = (error * batch[:, 10]).sum() / batch[:, 10].sum()
            loss = bce
            if ranked:
                sample = torch.randint(len(pairs), (len(ids),), generator=pair_rng)
                pair_batch = examples[pairs[sample]]
                _, share = model(pair_batch[..., :7], pair_batch[..., 7], pair_batch[..., 8])
                gap = share[:, 0] - share[:, 1]
                pair_loss = (BOOST_PAIR_MARGIN - gap).relu().mean()
                loss = bce + BOOST_PAIR_LOSS_WEIGHT * pair_loss
                bce_total += bce.item() * len(ids)
                pair_total += pair_loss.item() * len(ids)
                gap_total += gap.detach().mean().item() * len(ids)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_total += loss.item() * len(ids)
        row = {"epoch": epoch, "loss": loss_total / len(examples)}
        if ranked:
            row.update(weighted_bce=bce_total / len(examples), pair_loss=pair_total / len(examples),
                       mean_alpha_gap=gap_total / len(examples), matched_pairs=len(pairs))
            print(f"[rank] epoch {epoch:02d}/{epochs} | BCE {row['weighted_bce']:.4f} | "
                  f"pair loss {row['pair_loss']:.4f} | alpha gap {row['mean_alpha_gap']:+.1%}", flush=True)
        history.append(row)
    return model.eval(), history, len(examples)


@torch.inference_mode()
def gate_scores(model, inputs):
    f, margin, extra, _ = inputs
    scores, alpha = model(torch.from_numpy(f), torch.from_numpy(margin.copy()), torch.from_numpy(extra))
    return scores.numpy(), alpha.numpy()


def events_for(videos, confidence, decoders, threshold):
    return {v.name: decoders[v.name](confidence[v.name], threshold) for v in videos}


def threshold_trials(videos, confidence, decoders, metric):
    return [
        {"threshold": float(t), **metric(videos, events_for(videos, confidence, decoders, t))}
        for t in BOOST_GRID
    ]


def operating_point_key(row):
    delay = float("inf") if row["median_ms"] is None else row["median_ms"]
    return row["missed_events"], row["false_events"], delay, -row["threshold"]


def best_under(trials, budget):
    return min(
        (r for r in trials if r["false_per_min"] <= budget),
        key=operating_point_key,
    )


def select_weak_fixed_boost(videos, inputs, decoders, metric):
    best = None
    grid = []
    for coefficient in BOOST_STATIC_COEFFICIENTS:
        confidence = {v.name: inputs[v.name][1] + coefficient * inputs[v.name][2] for v in videos}
        trials = threshold_trials(videos, confidence, decoders, metric)
        pick = best_under(trials, BOOST_PRIMARY_BUDGET)
        grid.append({"coefficient": coefficient, **pick})
        key = (*operating_point_key(pick), coefficient)
        if best is None or key < best[0]:
            best = (key, coefficient, trials)
    return best[1], best[2], grid


def select_boost_window(videos, inputs_by_window, decoders, metric):
    choices = []
    for steps, inputs in inputs_by_window.items():
        fixed = {v.name: inputs[v.name][1] + inputs[v.name][2] for v in videos}
        trial = best_under(threshold_trials(videos, fixed, decoders, metric), BOOST_PRIMARY_BUDGET)
        choices.append((*operating_point_key(trial)[:3], steps))
    return min(choices)[-1]


def boost_scores(model, inputs, coefficient):
    _, margin, bonus, _ = inputs
    fixed = margin + bonus
    learned, alpha = gate_scores(model, inputs)
    if (learned < margin - 1e-6).any() or (learned > fixed + 1e-6).any():
        raise AssertionError("Gate score must stay between raw margin and fixed boost")
    return {"margin_only": margin, "fixed_boost": fixed,
            "weak_fixed_boost": margin + coefficient * bonus, "learned_boost": learned}, alpha


def add_bonus_diagnostics(totals, video, item, inputs, confidence, alpha, supervision):
    _, margin, bonus, _ = inputs
    target, weight = supervision(video, item)
    eligible = (bonus > 0) & (weight > 0)
    for label, value in (("correct", 1), ("incorrect", 0)):
        mask = eligible & (target == value)
        totals[label].update(
            candidate_frames=int(mask.sum()),
            fixed_bonus=float(bonus[mask].sum(dtype=np.float64)),
            weak_fixed_bonus=float((confidence["weak_fixed_boost"][mask] - margin[mask]).sum(dtype=np.float64)),
            learned_bonus=float((confidence["learned_boost"][mask] - margin[mask]).sum(dtype=np.float64)),
            alpha=float(alpha[mask].sum(dtype=np.float64)),
        )


def boost_validation_picks(videos, confidence, decoders, metric, weak_trials, coefficient):
    picks = {}
    for method in BOOST_METHODS:
        trials = weak_trials if method == "weak_fixed_boost" else threshold_trials(
            videos, confidence[method], decoders, metric)
        picks[method] = {str(budget): best_under(trials, budget) for budget in BOOST_BUDGETS}
    picks["weak_fixed_boost"] = {budget: {**row, "coefficient": coefficient}
                                 for budget, row in picks["weak_fixed_boost"].items()}
    return picks


def bonus_summary(totals, held_out):
    rows = []
    for label, sums in totals.items():
        count = sums["candidate_frames"]
        rows.append({
            "held_out": held_out,
            "candidate": label,
            "candidate_frames": count,
            "mean_fixed_bonus": sums["fixed_bonus"] / count if count else None,
            "mean_weak_fixed_bonus": sums["weak_fixed_bonus"] / count if count else None,
            "mean_learned_bonus": sums["learned_bonus"] / count if count else None,
            "mean_alpha": sums["alpha"] / count if count else None,
        })
    return rows


def check_boost_context(ns, epochs):
    required = ("registry", "cache", "SCORE_DIR", "video_for", "load_video_item",
                "persistence", "make_decoder", "supervision", "match_events", "score_events", "report",
                "write_json", "write_csv")
    missing = [name for name in required if name not in ns]
    if missing:
        raise RuntimeError("Run the IPN notebook's setup and metric definition cells through section 3 first. "
                           "Missing: " + ", ".join(missing))
    if epochs < 1:
        raise ValueError("epochs must be positive")


def missing_boost_caches(ns, names):
    score_dir = Path(ns["SCORE_DIR"])
    embedded = set(ns["cache"].namelist())
    return [name for name in names
            if f"scores/{name}.npz" not in embedded and not (score_dir / f"{name}.npz").is_file()]


def load_development_boost_scores(ns):
    registry, score_dir = ns["registry"], Path(ns["SCORE_DIR"])
    profiles = registry["development_profiles"]
    names = [name for group in profiles["expanded"].values() for name in group]
    profile = "pilot" if missing_boost_caches(ns, names) else "expanded"
    names = [name for group in profiles[profile].values() for name in group]
    if missing_boost_caches(ns, names):
        raise FileNotFoundError("Missing development score caches.")
    if set(names) & set(registry["official_test"]):
        raise ValueError("Development folds contain official test videos")
    videos = [ns["video_for"](name) for name in names]
    by_subject = {}
    for v in videos:
        by_subject.setdefault(v.subject, []).append(v)
    if len(by_subject) < BOOST_CALIBRATION_SUBJECTS + 2:
        raise ValueError("Two-person calibration needs at least four disjoint participants")
    items = {v.name: ns["load_video_item"](v, score_dir) for v in videos}
    return profile, videos, by_subject, items


def boost_development_folds(by_subject):
    people = sorted(by_subject)
    for i, held_out in enumerate(people):
        calibration = [people[(i + offset) % len(people)] for offset in range(1, BOOST_CALIBRATION_SUBJECTS + 1)]
        train = [v for subject in people if subject != held_out and subject not in calibration for v in by_subject[subject]]
        val = [v for subject in calibration for v in by_subject[subject]]
        yield held_out, calibration, train, val, by_subject[held_out]


def run_adaptive_boost_pilot(ns, epochs=12, seed=42):
    check_boost_context(ns, epochs)
    profile, videos, by_subject, items = load_development_boost_scores(ns)
    names = [v.name for v in videos]
    registry, score_dir = ns["registry"], Path(ns["SCORE_DIR"])
    decoders = {name: ns["make_decoder"](item) for name, item in items.items()}
    pool = {f"{method}/budget_{budget:g}": {} for budget in BOOST_BUDGETS for method in BOOST_METHODS}
    allow_bonus = {steps: {name: boost_inputs(item, steps) for name, item in items.items()}
                   for steps in BOOST_WINDOWS}
    prior = ns["persistence"]
    metric = ns["match_events"]
    parent = Path(ns.get("run_dir") or ns.get("OUTPUT_ROOT") or score_dir.parent)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    output = parent / f"adaptive_boost_cal2_weak_{stamp}_{uuid4().hex[:6]}"
    output.mkdir(parents=True)
    folds = []
    pooled_bonus = {"correct": Counter(), "incorrect": Counter()}
    print(f"[adaptive] {profile}: {len(videos)} development videos, {len(by_subject)} participants; "
          f"{BOOST_CALIBRATION_SUBJECTS} calibration participants per fold; CPU fitting", flush=True)
    for i, (held_out, calibration, train, val, check) in enumerate(boost_development_folds(by_subject)):

        steps = select_boost_window(val, allow_bonus, decoders, metric)
        inputs = allow_bonus[steps]
        coefficient, weak_trials, weak_grid = select_weak_fixed_boost(val, inputs, decoders, metric)
        model, history, fitted = fit_boost_gate(train, items, inputs, ns["supervision"], seed, epochs)
        torch.save(model.state_dict(), output / f"head_fold_{i + 1:02d}.pt")

        confidence = {method: {} for method in BOOST_METHODS}
        fold_bonus = {"correct": Counter(), "incorrect": Counter()}
        for v in val + check:
            scored, alpha = boost_scores(model, inputs[v.name], coefficient)
            np.testing.assert_allclose(scored["fixed_boost"], prior(items[v.name], steps), rtol=1e-6, atol=1e-7)
            for method, values in scored.items():
                confidence[method][v.name] = values
            if v.subject == held_out:
                add_bonus_diagnostics(fold_bonus, v, items[v.name], inputs[v.name],
                                      scored, alpha, ns["supervision"])

        scores = {}
        picks = boost_validation_picks(val, confidence, decoders, metric, weak_trials, coefficient)
        for method, choices in picks.items():
            scores[method] = {}
            for budget in BOOST_BUDGETS:
                pick = choices[str(budget)]
                events = events_for(check, confidence[method], decoders, pick["threshold"])
                key = f"{method}/budget_{budget:g}"
                pool[key].update(events)
                scores[method][str(budget)] = {"validation": pick, "check": metric(check, events)}

        for label, sums in fold_bonus.items():
            pooled_bonus[label].update(sums)
        row = {"held_out": held_out, "calibration_subjects": calibration, "window": steps,
               "fit_subjects": sorted({v.subject for v in train}), "fitted_frames": fitted,
               "weak_fixed_coefficient": coefficient, "weak_fixed_validation_grid": weak_grid,
               "bonus_diagnostics": bonus_summary(fold_bonus, held_out),
               "loss": history, "operating_points": scores}
        folds.append(row)
        results = [scores[m][str(BOOST_PRIMARY_BUDGET)]["check"] for m in BOOST_METHODS]
        print(f"[fold {i+1}/{len(by_subject)}] check {held_out} | calibration {', '.join(calibration)} | "
              f"window {steps} | weak boost coefficient {coefficient:g} | "
              + " · ".join(f"{m} {r['correct_events']}/{r['reference_events']} correct, "
                           f"{r['false_per_min']:.2f} FP/min" for m, r in zip(BOOST_METHODS, results)), flush=True)

    rows = []
    for budget in BOOST_BUDGETS:
        for method in BOOST_METHODS:
            key = f"{method}/budget_{budget:g}"
            if set(pool[key]) != set(names):
                raise ValueError(f"Missing pooled predictions for {key}")
            rows.append({"method": method, "validation_budget_per_min": budget,
                         **ns["score_events"](videos, pool[key])})
    ns["write_json"](output / "protocol.json", {
        "profile": profile, "score_signature": registry["signature"], "seed": seed, "epochs": epochs,
        "windows": list(BOOST_WINDOWS), "primary_validation_budget": BOOST_PRIMARY_BUDGET,
        "calibration_subjects_per_fold": BOOST_CALIBRATION_SUBJECTS,
        "weak_fixed_coefficient_grid": list(BOOST_STATIC_COEFFICIENTS),
        "bonus_diagnostics_scope": "held-out eligible candidate frames with a positive fixed bonus",
        "parameter_count": sum(p.numel() for p in BoostGate().parameters()),
        "videos": names, "official_test_used": False,
    })
    ns["write_json"](output / "folds.json", folds)
    pooled = bonus_summary(pooled_bonus, "all")
    ns["write_csv"](output / "bonus_diagnostics.csv",
                    pooled + [row for fold in folds for row in fold["bonus_diagnostics"]])
    ns["report"](output, "adaptive_oof", videos, items, rows, pool)
    print("\n留出检查的平均加分（只统计原规则有正加分的候选帧）")
    for row in pooled:
        label = "正确候选" if row["candidate"] == "correct" else "错误候选"
        if row["candidate_frames"]:
            print(f"{label} | {row['candidate_frames']:,} 帧 | 固定 {row['mean_fixed_bonus']:.4f} "
                  f"| 固定弱加分 {row['mean_weak_fixed_bonus']:.4f} "
                  f"| 学习 {row['mean_learned_bonus']:.4f} | 学习版平均加分比例 {row['mean_alpha']:.1%}")
        else:
            print(f"{label} | 无符合条件的候选帧")
    print(f"Saved {output}", flush=True)
    return output, rows, folds


def report_matched_boost_pairs(ns, output, matched_rows, coefficient, seed):
    values, old_alpha, ranked_alpha = (np.concatenate(parts) for parts in zip(*matched_rows))
    correct, incorrect = matched_boost_pairs(values, seed).T
    count = len(correct)
    caps = values[:, 8]
    shares = {"weak_fixed_boost": np.full(len(values), coefficient),
              "learned_boost": old_alpha, RANKED_BOOST_METHOD: ranked_alpha}
    rows = []
    for method, alpha in shares.items():
        bonus = alpha * caps
        gap = alpha[correct] - alpha[incorrect]
        row = {"method": method, "matched_pairs": count,
               "mean_absolute_cap_gap": float(np.abs(caps[correct] - caps[incorrect]).mean()) if count else None,
               "mean_alpha_correct": float(alpha[correct].mean()) if count else None,
               "mean_alpha_incorrect": float(alpha[incorrect].mean()) if count else None,
               "alpha_gap": float(gap.mean()) if count else None,
               "correct_higher_alpha_fraction": float((gap > 0).mean()) if count else None,
               "mean_bonus_correct": float(bonus[correct].mean()) if count else None,
               "mean_bonus_incorrect": float(bonus[incorrect].mean()) if count else None}
        rows.append(row)
        if count:
            print(f"[pairs] {method} | {count:,} pairs | correct / incorrect alpha "
                  f"{row['mean_alpha_correct']:.1%} / {row['mean_alpha_incorrect']:.1%} "
                  f"| gap {row['alpha_gap']:+.1%} "
                  f"| correct / incorrect bonus {row['mean_bonus_correct']:.4f} / "
                  f"{row['mean_bonus_incorrect']:.4f}", flush=True)
    ns["write_csv"](output / "matched_bonus_diagnostics.csv", rows)


def run_adaptive_boost_official52(ns, epochs=12, seed=42, *, ranked=False):
    check_boost_context(ns, epochs)
    registry, score_dir = ns["registry"], Path(ns["SCORE_DIR"])
    profile = registry["development_profiles"]["expanded"]
    split = {"train": profile["train"], "val": profile["val"], "test": registry["official_test"]}
    if tuple(map(len, split.values())) != (12, 6, 52):
        raise ValueError("Expected the expanded IPN split with 12 fit, 6 validation and 52 official test videos.")
    requested = [name for names in split.values() for name in names]
    if len(set(requested)) != len(requested):
        raise ValueError("Fit, validation and official test share a video.")
    missing = missing_boost_caches(ns, requested)
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} RGB score caches in {score_dir}: {', '.join(missing)}")

    train, val, test = ([ns["video_for"](name) for name in split[key]] for key in ("train", "val", "test"))
    people = [{v.subject for v in group} for group in (train, val, test)]
    if any(a & b for i, a in enumerate(people) for b in people[i+1:]):
        raise ValueError("Fit, validation and official test share a participant.")
    parent = Path(ns.get("run_dir") or ns.get("OUTPUT_ROOT") or score_dir.parent)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    prefix = "ranked_boost" if ranked else "adaptive_boost"
    output = parent / f"{prefix}_official52_{stamp}_{uuid4().hex[:6]}"
    output.mkdir(parents=True)

    print(f"[boost] Fit {len(train)} cached videos | calibration {len(val)} | official test {len(test)}",
          flush=True)
    development_items = {v.name: ns["load_video_item"](v, score_dir) for v in train + val}
    decoders = {v.name: ns["make_decoder"](development_items[v.name]) for v in val}
    by_window = {w: {v.name: boost_inputs(development_items[v.name], w) for v in val}
                 for w in BOOST_WINDOWS}
    metric = ns["match_events"]
    steps = select_boost_window(val, by_window, decoders, metric)
    inputs = {**by_window[steps], **{v.name: boost_inputs(development_items[v.name], steps) for v in train}}
    coefficient, weak_trials, weak_grid = select_weak_fixed_boost(val, inputs, decoders, metric)
    model, history, fitted = fit_boost_gate(train, development_items, inputs, ns["supervision"], seed, epochs)

    val_scores = {method: {} for method in BOOST_METHODS}
    for v in val:
        scored, _ = boost_scores(model, inputs[v.name], coefficient)
        np.testing.assert_allclose(scored["fixed_boost"], ns["persistence"](development_items[v.name], steps),
                                   rtol=1e-6, atol=1e-7)
        for method, values in scored.items():
            val_scores[method][v.name] = values
    picks = boost_validation_picks(val, val_scores, decoders, metric, weak_trials, coefficient)

    weights = output / "heads.pt"
    torch.save(model.state_dict(), weights)
    methods = BOOST_METHODS
    ranked_protocol = {}
    if ranked:
        methods = ("weak_fixed_boost", "learned_boost", RANKED_BOOST_METHOD)
        ranked_model, ranked_history, _ = fit_boost_gate(
            train, development_items, inputs, ns["supervision"], seed, epochs, ranked=True)
        ranked_val = {v.name: gate_scores(ranked_model, inputs[v.name])[0] for v in val}
        ranked_trials = threshold_trials(val, ranked_val, decoders, metric)
        picks[RANKED_BOOST_METHOD] = {str(b): best_under(ranked_trials, b) for b in BOOST_BUDGETS}
        picks = {method: picks[method] for method in methods}
        ranked_weights = output / "ranked_head.pt"
        torch.save(ranked_model.state_dict(), ranked_weights)
        ns["write_json"](output / "ranked_training.json", ranked_history)
        ranked_protocol = {"pairwise_training": {
            "matched_training_pairs": ranked_history[0]["matched_pairs"],
            "bin_widths": dict(zip(("current_margin", "minimum_margin", "mean_margin", "margin_change"),
                                   BOOST_PAIR_BIN_WIDTHS)),
            "max_pairs_per_bin": BOOST_PAIR_MAX_PER_BIN,
            "alpha_margin": BOOST_PAIR_MARGIN, "loss_weight": BOOST_PAIR_LOSS_WEIGHT,
            "ranked_weights_sha256": sha256(ranked_weights.read_bytes()).hexdigest(),
        }}
    lock_path = output / "lock.json"
    ns["write_json"](lock_path, {
        "score_signature": registry["signature"], "seed": seed, "epochs": epochs, "split": split,
        "fit_subjects": sorted(people[0]), "calibration_subjects": sorted(people[1]),
        "test_subjects": sorted(people[2]), "window": steps,
        "primary_validation_budget": BOOST_PRIMARY_BUDGET, "budgets": list(BOOST_BUDGETS),
        "weak_fixed_coefficient": coefficient, "weak_fixed_validation_grid": weak_grid,
        "validation_picks": picks, "fitted_frames": fitted,
        "weights_sha256": sha256(weights.read_bytes()).hexdigest(),
        **ranked_protocol,
    })
    ns["write_json"](output / "training.json", history)
    print(f"[boost] Locked window={steps}, weak coefficient={coefficient:g} | {lock_path}", flush=True)
    for method, choices in picks.items():
        row = choices[str(BOOST_PRIMARY_BUDGET)]
        print(f"[val] {method} | threshold {row['threshold']:.4f} | "
              f"{row['false_per_min']:.2f} FP/min | {row['correct_events']}/{row['reference_events']} correct")

    # Load the saved configuration before touching the official test score arrays.
    lock = json.loads(lock_path.read_text())
    if registry["signature"] != lock["score_signature"] or sha256(weights.read_bytes()).hexdigest() != lock["weights_sha256"]:
        raise ValueError("Saved weights or frozen score signature differ from lock.json.")
    frozen = BoostGate()
    frozen.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    frozen.eval()
    if ranked:
        if sha256(ranked_weights.read_bytes()).hexdigest() != lock["pairwise_training"]["ranked_weights_sha256"]:
            raise ValueError("Saved ranked weights differ from lock.json.")
        frozen_ranked = BoostGate()
        frozen_ranked.load_state_dict(torch.load(ranked_weights, map_location="cpu", weights_only=True))
        frozen_ranked.eval()

    test_items, test_decoders = {}, {}
    test_scores = {method: {} for method in methods}
    totals = {"correct": Counter(), "incorrect": Counter()}
    matched_rows = []
    for v in test:
        item = ns["load_video_item"](v, score_dir)
        test_items[v.name] = item
        test_decoders[v.name] = ns["make_decoder"](item)
        prepared = boost_inputs(item, lock["window"])
        scored, alpha = boost_scores(frozen, prepared, lock["weak_fixed_coefficient"])
        if ranked:
            scored[RANKED_BOOST_METHOD], ranked_alpha = gate_scores(frozen_ranked, prepared)
            examples, eligible = boost_examples(v, item, prepared, ns["supervision"])
            matched_rows.append((examples, alpha[eligible], ranked_alpha[eligible]))
        for method in methods:
            test_scores[method][v.name] = scored[method]
        add_bonus_diagnostics(totals, v, item, prepared, scored, alpha, ns["supervision"])

    rows, emitted = [], {}
    for budget in lock["budgets"]:
        for method in methods:
            threshold = lock["validation_picks"][method][str(budget)]["threshold"]
            events = events_for(test, test_scores[method], test_decoders, threshold)
            emitted[f"{method}/budget_{budget:g}"] = events
            rows.append({"method": method, "validation_budget_per_min": budget, "threshold": threshold,
                         **ns["score_events"](test, events)})
    report_name = "official_52_ranked_boost" if ranked else "official_52_boost"
    ns["report"](output, report_name, test, test_items, rows, emitted)
    ns["write_csv"](output / "bonus_diagnostics.csv", bonus_summary(totals, "official_52"))
    if ranked:
        report_matched_boost_pairs(ns, output, matched_rows, lock["weak_fixed_coefficient"], seed)

    previously_viewed = set(registry.get("test_sample", []))
    viewed_people = {v.subject for v in test if v.name in previously_viewed}
    if viewed_people and not ranked:
        other = [v for v in test if v.subject not in viewed_people]
        other_names = {v.name for v in other}
        other_emitted = {key: {name: events for name, events in values.items() if name in other_names}
                         for key, values in emitted.items()}
        other_rows = [
            {**row, **ns["score_events"](other, other_emitted[f"{row['method']}/budget_{row['validation_budget_per_min']:g}"])}
            for row in rows
        ]
        ns["report"](output, "official_boost_other_subjects", other, test_items, other_rows, other_emitted)
    print(f"Saved {output}", flush=True)
    return output, rows, lock


class PretrainedBonus(nn.Module):
    """Apply a bounded share of the consistency bonus using four causal signals."""

    def __init__(self, initial_share=0.25):
        super().__init__()
        share = np.clip(initial_share, 0.05, 0.95)
        self.bias = nn.Parameter(torch.tensor(np.log(share / (1 - share)), dtype=torch.float32))
        self.weights = nn.Parameter(torch.zeros(len(BONUS_FEATURES)))

    def forward(self, features, margin, bonus):
        share = (features @ self.weights + self.bias).sigmoid()
        return margin + share * bonus, share


def pretrained_bonus_inputs(item, steps):
    inputs = boost_inputs(item, steps)
    features, margin, bonus, _ = inputs
    candidate = item["candidate"]
    flips = np.zeros(len(candidate), dtype=np.float32)
    flips[1:] = (candidate[1:] >= 0) & (candidate[:-1] >= 0) & (candidate[1:] != candidate[:-1])
    cumulative = np.r_[0, flips.cumsum()]
    end = np.arange(1, len(candidate) + 1)
    recent = (cumulative[end] - cumulative[np.maximum(end - 15, 0)]) / 15
    context = np.column_stack((features[:, 1] - 0.5, features[:, 3],
                               features[:, 5] - 0.5, recent)).astype(np.float32)
    return tuple(torch.from_numpy(a.copy()) for a in (context, margin, bonus))


def first_correct_targets(video, item):
    frames, candidate = item["frame"], item["candidate"]
    sequences = []
    for label, start, end in video.events:
        indices = np.flatnonzero((frames >= start) & (frames <= end) & (candidate >= 0))
        correct = candidate[indices] == label
        if correct.any():
            sequences.append((indices, correct, (frames[indices] - start) / BONUS_DECAY_FRAMES))
    if not sequences:
        return None
    shape = (len(sequences), max(len(indices) for indices, _, _ in sequences))
    indices = np.zeros(shape, dtype=np.int64)
    valid = np.zeros(shape, dtype=bool)
    correct = np.zeros(shape, dtype=bool)
    delay = np.zeros(shape, dtype=np.float32)
    for i, (event_indices, event_correct, event_delay) in enumerate(sequences):
        size = len(event_indices)
        indices[i, :size] = event_indices
        valid[i, :size] = True
        correct[i, :size] = event_correct
        delay[i, :size] = event_delay
    return tuple(torch.from_numpy(a) for a in (indices, valid, correct, delay))


def first_correct_loss(logit, sequences):
    indices, valid, correct, delay = sequences
    window = logit[indices]
    no_trigger = torch.where(valid, F.logsigmoid(-window), 0.0)
    prior_survival = F.pad(no_trigger.cumsum(dim=1)[:, :-1], (1, 0))
    early_correct = (F.logsigmoid(window) + prior_survival - delay).masked_fill(~correct, -torch.inf)
    return -torch.logsumexp(early_correct, dim=1).mean()


def fit_pretrained_bonus(videos, items, inputs, supervision, reference, initial_share, epochs, seed):
    generator = torch.Generator().manual_seed(seed)
    model = PretrainedBonus(initial_share)
    initial_bias = model.bias.detach().clone()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    batches = []
    for v in videos:
        target, weight = (torch.from_numpy(a) for a in supervision(v, items[v.name]))
        eligible = (inputs[v.name][2] > 0) & (weight > 0)
        if eligible.any():
            batches.append((inputs[v.name], target, weight, eligible, first_correct_targets(v, items[v.name])))
    if not batches or not any(seq is not None for _, _, _, _, seq in batches):
        raise ValueError("Pretraining requires usable candidates with labeled gesture intervals.")
    history = []
    for epoch in range(1, epochs + 1):
        total = 0.0
        for idx in torch.randperm(len(batches), generator=generator).tolist():
            features, target, weight, eligible, sequences = batches[idx]
            score, _ = model(*features)
            logit = (score - reference) / BONUS_TEMPERATURE
            frame_loss = F.binary_cross_entropy_with_logits(logit[eligible], target[eligible],
                                                             weight=weight[eligible])
            timing_loss = first_correct_loss(logit, sequences) if sequences is not None else 0.0
            shrinkage = model.weights.square().sum() + (model.bias - initial_bias).square()
            loss = timing_loss + 0.25 * frame_loss + 0.05 * shrinkage
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item()
        history.append({"epoch": epoch, "loss": total / len(batches)})
        print(f"[pretrain] epoch {epoch:02d}/{epochs} | loss {history[-1]['loss']:.4f}", flush=True)
    return model.eval(), history


@torch.inference_mode()
def pretrained_bonus_scores(model, item, steps, coefficient):
    inputs = pretrained_bonus_inputs(item, steps)
    _, margin, bonus = inputs
    learned, share = model(*inputs)
    return {"margin_only": margin.numpy(), "fixed_boost": (margin + bonus).numpy(),
            "weak_fixed_boost": (margin + coefficient * bonus).numpy(),
            "pretrained_bonus": learned.numpy()}, share.numpy(), inputs


def pretrained_bonus_splits(ns):
    registry = ns["registry"]
    profile = registry["development_profiles"]["expanded"]
    test = [ns["video_for"](name) for name in registry["official_test"]]
    viewed = {ns["video_for"](name).subject for name in registry["test_sample"]}
    split = {role: [ns["video_for"](name) for name in profile[role]] for role in ("train", "val", "check")}
    split["generalization"] = [v for v in test if v.subject not in viewed]
    people = [{v.subject for v in group} for group in (split["train"], split["val"], split["check"], test)]
    if any(a & b for i, a in enumerate(people) for b in people[i + 1:]):
        raise ValueError("Training, validation, pilot and official test must use disjoint participants.")
    return split


def require_pretrained_caches(ns, videos):
    missing = missing_boost_caches(ns, [v.name for v in videos])
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} score caches: {', '.join(missing)}")


def run_pretrained_bonus_pilot(ns, epochs=12, seed=42):
    check_boost_context(ns, epochs)
    split = pretrained_bonus_splits(ns)
    train, val, pilot = (split[role] for role in ("train", "val", "check"))
    require_pretrained_caches(ns, train + val + pilot)
    score_dir = Path(ns["SCORE_DIR"])
    items = {v.name: ns["load_video_item"](v, score_dir) for v in train + val}
    decoder = {v.name: ns["make_decoder"](items[v.name]) for v in train + val}
    rule_inputs = {w: {v.name: boost_inputs(items[v.name], w) for v in train + val} for w in BOOST_WINDOWS}
    metric = ns["match_events"]
    steps = select_boost_window(train, rule_inputs, decoder, metric)
    prior_share, prior_trials, _ = select_weak_fixed_boost(train, rule_inputs[steps], decoder, metric)
    reference = best_under(prior_trials, BOOST_PRIMARY_BUDGET)["threshold"]
    # Keep the surrogate in the score range even when the training rule abstains completely.
    reference = min(reference, 0.95)
    inputs = {v.name: pretrained_bonus_inputs(items[v.name], steps) for v in train}
    model, history = fit_pretrained_bonus(train, items, inputs, ns["supervision"],
                                          reference, prior_share, epochs, seed)
    coefficient, weak_trials, _ = select_weak_fixed_boost(val, rule_inputs[steps], decoder, metric)
    scores = {v.name: pretrained_bonus_scores(model, items[v.name], steps, coefficient)[0] for v in val}
    picks = {}
    for method in PRETRAINED_METHODS:
        trials = weak_trials if method == "weak_fixed_boost" else threshold_trials(
            val, {v.name: scores[v.name][method] for v in val}, decoder, metric)
        picks[method] = {str(budget): best_under(trials, budget) for budget in BOOST_BUDGETS}

    parent = Path(ns.get("run_dir") or ns.get("OUTPUT_ROOT") or score_dir.parent)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    output = parent / f"pretrained_bonus_{stamp}_{uuid4().hex[:6]}"
    output.mkdir(parents=True)
    weights = output / "head.pt"
    torch.save(model.state_dict(), weights)
    ns["write_json"](output / "training.json", history)
    ns["write_json"](output / "lock.json", {
        "version": BONUS_VERSION, "score_signature": ns["registry"]["signature"],
        "weights_sha256": sha256(weights.read_bytes()).hexdigest(),
        "split": {role: [v.name for v in group] for role, group in split.items()},
        "subjects": {role: sorted({v.subject for v in group}) for role, group in split.items()},
        "features": list(BONUS_FEATURES), "bias": model.bias.item(),
        "coefficients": dict(zip(BONUS_FEATURES, model.weights.tolist())),
        "window": steps, "weak_fixed_coefficient": coefficient,
        "training_midpoint": reference, "training_initial_share": prior_share,
        "temperature": BONUS_TEMPERATURE, "delay_decay_frames": BONUS_DECAY_FRAMES,
        "seed": seed, "epochs": epochs, "budgets": list(BOOST_BUDGETS),
        "primary_budget": BOOST_PRIMARY_BUDGET, "validation_picks": picks,
    })
    print(f"[lock] {output}", flush=True)
    return output, evaluate_pretrained_bonus(ns, output, "check")


def evaluate_pretrained_bonus(ns, output, role):
    role_label = {"check": "pretrained_bonus_pilot", "generalization": "pretrained_bonus_generalization"}[role]
    output = Path(output)
    lock = json.loads((output / "lock.json").read_text())
    weights = output / "head.pt"
    if (lock["version"] != BONUS_VERSION or lock["features"] != list(BONUS_FEATURES)
            or lock["score_signature"] != ns["registry"]["signature"]
            or lock["weights_sha256"] != sha256(weights.read_bytes()).hexdigest()):
        raise ValueError("The saved head, feature version or frozen RGB scores do not match lock.json.")
    split = pretrained_bonus_splits(ns)
    if any(lock["split"][key] != [v.name for v in group] for key, group in split.items()):
        raise ValueError("The notebook's participant split does not match the saved experiment.")
    videos = split[role]
    require_pretrained_caches(ns, videos)
    model = PretrainedBonus()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.eval()
    score_dir = Path(ns["SCORE_DIR"])
    items = {v.name: ns["load_video_item"](v, score_dir) for v in videos}
    decoders = {name: ns["make_decoder"](item) for name, item in items.items()}
    scores = {method: {} for method in PRETRAINED_METHODS}
    diagnostics = []
    for v in videos:
        scored, share, (features, _, bonus) = pretrained_bonus_scores(
            model, items[v.name], lock["window"], lock["weak_fixed_coefficient"])
        for method, values in scored.items():
            scores[method][v.name] = values
        target, weight = ns["supervision"](v, items[v.name])
        delta = bonus.numpy()
        for label, group in (("early_correct", weight > 1), ("late_correct", (target == 1) & (weight == 1)),
                             ("incorrect", (target == 0) & (weight > 0))):
            eligible = (delta > 0) & group
            if eligible.any():
                diagnostics.append({
                    "subject": v.subject, "video": v.name, "candidates": label, "frames": int(eligible.sum()),
                    "mean_fixed_bonus": float(delta[eligible].mean()),
                    "mean_weak_bonus": float((delta[eligible] * lock["weak_fixed_coefficient"]).mean()),
                    "mean_learned_bonus": float((delta[eligible] * share[eligible]).mean()),
                    "mean_share": float(share[eligible].mean()),
                    **{f"mean_logit_{name}": float((features[eligible, i] * model.weights[i].detach()).mean())
                       for i, name in enumerate(BONUS_FEATURES)},
                })
    rows, emitted = [], {}
    for budget in lock["budgets"]:
        for method in PRETRAINED_METHODS:
            threshold = lock["validation_picks"][method][str(budget)]["threshold"]
            events = events_for(videos, scores[method], decoders, threshold)
            emitted[f"{method}/budget_{budget:g}"] = events
            rows.append({"method": method, "validation_budget_per_min": budget, "threshold": threshold,
                         **ns["score_events"](videos, events)})
    ns["report"](output, role_label, videos, items, rows, emitted)
    if diagnostics:
        ns["write_csv"](output / f"{role_label}_bonus_diagnostics.csv", diagnostics)
        for label in ("early_correct", "late_correct", "incorrect"):
            group = [row for row in diagnostics if row["candidates"] == label]
            if group:
                count = sum(row["frames"] for row in group)
                weak = sum(row["frames"] * row["mean_weak_bonus"] for row in group) / count
                learned = sum(row["frames"] * row["mean_learned_bonus"] for row in group) / count
                print(f"[bonus] {label} | {count:,} eligible frames | weak {weak:.4f} | learned {learned:.4f}")
    print(f"[head] bias {lock['bias']:+.3f} | " +
          " · ".join(f"{name} {value:+.3f}" for name, value in lock["coefficients"].items()), flush=True)
    print(f"Saved {output}", flush=True)
    return rows


if __name__ == "__main__" and globals().get("RUN_ADAPTIVE_BOOST", True):
    mode = globals().get("BOOST_RUN_MODE", "oof")
    if mode in {"official52", "ranked_official52"}:
        boost_output, boost_rows, boost_lock = run_adaptive_boost_official52(
            globals(), ranked=mode == "ranked_official52")
    elif mode == "oof":
        boost_output, boost_rows, boost_folds = run_adaptive_boost_pilot(globals())
    elif mode == "pretrained_pilot":
        pretrained_bonus_dir, pretrained_bonus_rows = run_pretrained_bonus_pilot(globals())
    elif mode == "pretrained_generalization":
        pretrained_bonus_rows = evaluate_pretrained_bonus(globals(), pretrained_bonus_dir, "generalization")
    else:
        raise ValueError("Select 'oof', 'official52', 'ranked_official52', 'pretrained_pilot' or 'pretrained_generalization'.")
