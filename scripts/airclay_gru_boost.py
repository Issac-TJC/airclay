"""AirClay experiment 2, GRU side: GRU frame scores -> Issac's boost heads -> IPN-style trigger decoder.

Protocol follows run_adaptive_boost_official52 in notebooks/ipn_adaptive_boost_pilot.py:
fit heads on the training people, select window / weak coefficient / thresholds on the
validation person, freeze, then score the test person once.

Usage (from the repo root; commands and results in docs/EXPERIMENTS.md, "Experiment 2"):
    .venv/bin/python scripts/airclay_gru_boost.py --checkpoint runs/gru_seed42/best.pt \
        --split data/split_v2_ema.json --fine-grid --output runs/gru_boost_s42
"""
import argparse
import json
import sys
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from airclay.data_tools.dataset import label_at, read_recording, validate_split  # noqa: E402
from airclay.learning.features import LABELS, Resampler  # noqa: E402
from airclay.learning.boost import file_digest
from airclay.learning.inference import Predictor  # noqa: E402

# Issac's boost code, run unchanged up to the IPN-specific runners.
_src = (REPO / "notebooks/ipn_adaptive_boost_pilot.py").read_text()
boost = {}
exec(compile(_src[:_src.index("\ndef check_boost_context")], "ipn_adaptive_boost_pilot.py", "exec"), boost)

FPS = 30
ACTIVE = LABELS[1:]  # candidates: sculpt, orbit, resize
METHODS = ("margin_only", "fixed_boost", "weak_fixed_boost", "learned_boost", "ranked_boost")


# ---- copied from notebooks/AirClay_IPN_Full_Comparison_Colab.ipynb ----
@dataclass(frozen=True)
class Video:
    name: str
    subject: str
    frames: int
    events: tuple


def prepare_scores(frames, detector, probabilities, available):
    order = np.sort(probabilities, axis=1)
    top1 = order[:, -1]
    margin = top1 - order[:, -2]
    entropy = -np.sum(probabilities * np.log(probabilities.clip(min=1e-8)), axis=1)
    entropy = entropy / np.log(probabilities.shape[1])
    candidate = np.where(available, probabilities.argmax(axis=1), -1)
    features = np.column_stack((detector[:, 1], available,
                                np.where(available, top1, 0),
                                np.where(available, margin, 0),
                                np.where(available, entropy, 0))).astype(np.float32, copy=False)
    return {"frame": frames, "candidate": candidate, "margin": margin, "features": features,
            "det": detector, "clf": probabilities, "available": available}


def persistence(item, steps):
    margin = item["margin"]
    candidate = item["candidate"]
    minimum = margin.copy()
    stable = candidate >= 0
    for lag in range(1, steps):
        stable[:lag] = False
        stable[lag:] &= candidate[lag:] == candidate[:-lag]
        minimum[lag:] = np.minimum(minimum[lag:], margin[:-lag])
    return np.where(stable, np.maximum(margin, minimum + .6 * (1 - minimum)), margin)


def make_decoder(item):
    candidate = item["candidate"]
    inactive = candidate < 0
    segment = np.cumsum(inactive & np.r_[False, inactive[:-1]])

    def decode(scores, threshold):
        accepted = np.flatnonzero(~inactive & (scores >= threshold))
        if len(accepted) == 0:
            return []
        labels = candidate[accepted]
        segments = segment[accepted]
        first = np.r_[True, (labels[1:] != labels[:-1]) | (segments[1:] != segments[:-1])]
        return list(zip(item["frame"][accepted[first]].tolist(), labels[first].tolist()))

    return decode


def supervision(video, item):
    frames = item["frame"]
    candidate = item["candidate"]
    valid = candidate >= 0
    target = np.zeros(len(frames), dtype=np.float32)
    weights = valid.astype(np.float32)
    for label, first, last in video.events:
        correct = (frames >= first) & (frames <= last) & (candidate == label)
        target[correct] = 1
        weights[correct & (frames < first + 15)] *= 2
    return target, weights


def edit_distance(reference, predicted):
    previous = list(range(len(predicted) + 1))
    for index, target in enumerate(reference, 1):
        row = [index]
        for pos, guess in enumerate(predicted, 1):
            row.append(min(previous[pos] + 1, row[-1] + 1, previous[pos - 1] + (target != guess)))
        previous = row
    return previous[-1]


def match_events(videos, events_by_video):
    counts = Counter()
    frame_delays = []
    no_frames = 0
    for video in videos:
        no_frames += video.frames
        starts = [start for _, start, _ in video.events]
        counts["reference"] += len(video.events)
        matched = set()
        emitted = events_by_video[video.name]
        for frame, label in emitted:
            idx = bisect_right(starts, frame) - 1
            if idx < 0 or frame > video.events[idx][2]:
                counts["idle"] += 1
            elif video.events[idx][0] != label:
                counts["wrong_class"] += 1
            elif idx in matched:
                counts["duplicate"] += 1
            else:
                matched.add(idx)
                frame_delays.append(frame - starts[idx])
        counts["correct"] += len(matched)
    total = counts["reference"]
    delays = np.asarray(frame_delays, dtype=np.float64) * (1000 / FPS)
    false = counts["idle"] + counts["wrong_class"] + counts["duplicate"]
    return {"reference_events": total, "correct_events": counts["correct"], "false_events": false,
            "false_per_min": false * FPS * 60 / no_frames,
            "idle_events": counts["idle"], "wrong_class_events": counts["wrong_class"],
            "duplicate_events": counts["duplicate"],
            "missed_events": total - counts["correct"], "miss_rate": (total - counts["correct"]) / total,
            "median_ms": float(np.median(delays)) if len(delays) else None,
            "p90_ms": float(np.quantile(delays, .9)) if len(delays) else None,
            "correct_by_200_ms": sum(d <= 6 for d in frame_delays),
            "correct_by_500_ms": sum(d <= 15 for d in frame_delays)}


def score_events(videos, events_by_video):
    metrics = match_events(videos, events_by_video)
    dist = sum(edit_distance([label for label, _, _ in v.events],
                             [label for _, label in events_by_video[v.name]]) for v in videos)
    return {**metrics, "levenshtein_accuracy": 1 - dist / metrics["reference_events"]}
# ---- end of copied notebook code ----


def gru_probabilities(predictor, sample):
    """Predictor.step, but return softmax over the four labels (idle during warm-up)."""
    take_id = sample.get("take_id")
    if take_id != predictor.previous_take_id:
        predictor.buffer.clear()
        predictor.previous_take_id = take_id
    predictor.buffer.append(predictor.features.step(sample))
    if len(predictor.buffer) < predictor.buffer.maxlen:
        return np.array([1., 0., 0., 0.])
    with torch.inference_mode():
        x = torch.from_numpy(np.stack(predictor.buffer)).unsqueeze(0)
        return torch.softmax(predictor.model(x)[0].double(), -1).numpy()


def score_recording(path, checkpoint):
    """One causal pass at the model rate; candidate = top active class whenever idle is not the argmax."""
    _, frames, ann = read_recording(path, True, False)
    predictor = Predictor(checkpoint, "gru")
    resampler = Resampler(predictor.cfg["fps"])
    probs, truth = [], []
    for frame in frames:
        for sample in resampler.push(frame):
            probs.append(gru_probabilities(predictor, sample))
            truth.append(label_at(sample["timestamp_ms"], ann))
    probs = np.asarray(probs)
    truth = np.asarray(truth)
    active = probs[:, 1:]
    classifier = active / active.sum(axis=1, keepdims=True).clip(min=1e-12)
    detector = np.column_stack((probs[:, 0], 1 - probs[:, 0]))
    available = probs.argmax(axis=1) != 0
    item = prepare_scores(np.arange(len(probs)), detector, classifier, available)
    events, start = [], None
    for i, label in enumerate(np.r_[truth, 0]):
        if start is not None and label != truth[start]:
            events.append((int(truth[start]) - 1, start, i - 1))
            start = None
        if start is None and label > 0 and i < len(truth):
            start = i
    name = Path(path).name
    return Video(name, name.split("_")[0], len(probs), tuple(events)), item, probs, truth


def run(args):
    if args.fine_grid:
        # GRU margins pile up just below 1; add log-spaced steps between 0.9 and 1 - 1e-8.
        boost["BOOST_GRID"] = np.unique(np.r_[boost["BOOST_GRID"], 1 - np.logspace(-8, -1, 141)])
    split = json.loads(Path(args.split).read_text())
    validate_split(split)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    groups, items = {}, {}
    for part in ("train", "val", "test"):
        groups[part] = []
        for path in split["recordings"][part]:
            video, item, probs, truth = score_recording(path, args.checkpoint)
            groups[part].append(video)
            items[video.name] = item
            np.savez_compressed(out / f"scores_{video.name}.npz", probs=probs, truth=truth)
            print(f"[score] {part} {video.name}: {video.frames} frames, {len(video.events)} events", flush=True)
    train, val, test = groups["train"], groups["val"], groups["test"]
    people = [{v.subject for v in g} for g in (train, val, test)]
    if any(a & b for i, a in enumerate(people) for b in people[i + 1:]):
        raise ValueError("Fit, validation and test share a participant")

    decoders = {v.name: make_decoder(items[v.name]) for v in val}
    by_window = {w: {v.name: boost["boost_inputs"](items[v.name], w) for v in val} for w in boost["BOOST_WINDOWS"]}
    steps = boost["select_boost_window"](val, by_window, decoders, match_events)
    inputs = {**by_window[steps], **{v.name: boost["boost_inputs"](items[v.name], steps) for v in train}}
    coefficient, weak_trials, weak_grid = boost["select_weak_fixed_boost"](val, inputs, decoders, match_events)
    model, history, fitted = boost["fit_boost_gate"](train, items, inputs, supervision, args.head_seed, args.epochs)
    ranked, ranked_history, _ = boost["fit_boost_gate"](train, items, inputs, supervision, args.head_seed,
                                                         args.epochs, ranked=True)
    val_scores = {m: {} for m in boost["BOOST_METHODS"]}
    for v in val:
        scored, _ = boost["boost_scores"](model, inputs[v.name], coefficient)
        np.testing.assert_allclose(scored["fixed_boost"], persistence(items[v.name], steps), rtol=1e-6, atol=1e-7)
        for m, values in scored.items():
            val_scores[m][v.name] = values
    picks = boost["boost_validation_picks"](val, val_scores, decoders, match_events, weak_trials, coefficient)
    ranked_val = {v.name: boost["gate_scores"](ranked, inputs[v.name])[0] for v in val}
    ranked_trials = boost["threshold_trials"](val, ranked_val, decoders, match_events)
    picks["ranked_boost"] = {str(b): boost["best_under"](ranked_trials, b) for b in boost["BOOST_BUDGETS"]}
    lock = {"checkpoint": args.checkpoint, "head_seed": args.head_seed, "epochs": args.epochs,
            "threshold_grid_size": len(boost["BOOST_GRID"]), "fine_grid": args.fine_grid,
            "fit": [v.name for v in train], "calibration": [v.name for v in val], "test": [v.name for v in test],
            "checkpoint_sha256": file_digest(args.checkpoint),
            "window": steps, "weak_fixed_coefficient": coefficient, "weak_fixed_validation_grid": weak_grid,
            "validation_picks": picks, "fitted_frames": fitted}
    (out / "lock.json").write_text(json.dumps(lock, indent=2))
    lock_digest = file_digest(out / "lock.json")
    for name, head in (("learned", model), ("ranked", ranked)):
        torch.save({"method": f"{name}_boost", "lock_sha256": lock_digest,
                    "state_dict": head.state_dict()}, out / f"{name}_head.pt")
    (out / "training.json").write_text(json.dumps({"learned": history, "ranked": ranked_history}, indent=2))
    print(f"[lock] window={steps} weak coefficient={coefficient:g} fitted frames={fitted}", flush=True)

    # Test scores are computed only after the lock is written.
    test_scores = {m: {} for m in METHODS}
    test_decoders = {}
    for v in test:
        prepared = boost["boost_inputs"](items[v.name], steps)
        scored, _ = boost["boost_scores"](model, prepared, coefficient)
        scored["ranked_boost"] = boost["gate_scores"](ranked, prepared)[0]
        test_decoders[v.name] = make_decoder(items[v.name])
        for m in METHODS:
            test_scores[m][v.name] = scored[m]
    rows = []
    for budget in boost["BOOST_BUDGETS"]:
        for m in METHODS:
            threshold = picks[m][str(budget)]["threshold"]
            events = boost["events_for"](test, test_scores[m], test_decoders, threshold)
            rows.append({"method": m, "validation_budget_per_min": budget, "threshold": threshold,
                         **score_events(test, events)})
    (out / "test_rows.json").write_text(json.dumps(rows, indent=2))
    for r in rows:
        if r["validation_budget_per_min"] == boost["BOOST_PRIMARY_BUDGET"]:
            print(f"[test] {r['method']:17s} hits {r['correct_events']}/{r['reference_events']} "
                  f"FP/min {r['false_per_min']:.2f} early {r['correct_by_500_ms']} "
                  f"P50 {r['median_ms']} LA {r['levenshtein_accuracy']:.1%}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--head-seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--fine-grid", action="store_true")
    run(parser.parse_args())
