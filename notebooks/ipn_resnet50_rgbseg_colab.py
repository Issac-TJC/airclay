"""Paste into a Colab cell after the original setup and the BoostGate definitions."""

from datetime import datetime, timezone
from functools import lru_cache
from hashlib import file_digest, sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import time
from uuid import uuid4

import numpy as np
from PIL import Image
import torch
from torch import nn


RGBSEG_METHODS = ("vanilla", "weak_fixed_boost", "learned_boost", "ranked_boost")
RGBSEG_CLASSIFIER = "ipnClfRs_jes32rb32_resnet-50.pth"
RGBSEG_CLASSIFIER_ID = "1A9aklIUUCOJKbbBNqdVKzQQACNjsTU_e"
RGBSEG_OFFICIAL_25_SHA = "7cc419c36458ee3e5c856e150bf061ede3f704cb5376cc9131c3d6ae21c98cc9"
RGBSEG_DETECTOR = "ipnDetRs_sc8b64_resnetl-10.pth"
RGBSEG_DETECTOR_SHA = "f9516b49e3bcc388f276c7c051706ed7a3b1a5b6df10d348d220b56609f8c99b"
RGBSEG_MASK_ID = "1qi5Hm56eUrXCzQVveb1yqFJq6uGQPMDj"
RGBSEG_SCORE_VERSION = "rgbseg-rgb-plus-luma-meanR-8x32-stride1-ma4-fp32-v1"


def rgbseg_hash(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def rgbseg_split(ns):
    registry = ns["registry"]
    profile = registry["development_profiles"]["expanded"]
    names = {role: list(clips) for role, clips in (
        ("train", profile["train"]), ("val", profile["val"]), ("test", registry["official_test"]))}
    videos = {role: [ns["video_for"](name) for name in clips] for role, clips in names.items()}
    people = {role: {video.subject for video in clips} for role, clips in videos.items()}
    train, val, test = people.values()
    if (tuple(map(len, names.values())) != (12, 6, 52)
            or len({name for clips in names.values() for name in clips}) != 70
            or len(test) != 13 or train & val or train & test or val & test
            or sum(len(video.events) for video in videos["test"]) != 1097):
        raise ValueError("Expected 12 fit, 6 calibration, and all official 52 IPN videos with disjoint subjects.")
    return names, videos, people


def rgbseg_extract_masks(archive, root, videos):
    """Extract just the required frame range and never trust archive paths."""
    pending = {}
    for video in videos:
        folder = root / video.name
        marker = folder / ".verified"
        last = video.frames - 1
        if not (marker.is_file() and marker.read_text() == str(last)
                and (folder / "000001.jpg").is_file() and (folder / f"{last:06d}.jpg").is_file()):
            pending[video.name] = (last, set())
    if not pending:
        return
    print(f"[RGB-Seg masks] Reading {archive.name} for {len(pending)} videos", flush=True)
    with tarfile.open(archive, "r|gz") as tar:
        for entry in tar:
            filename = PurePosixPath(entry.name)
            if not entry.isfile() or filename.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            name, _, frame = filename.stem.rpartition("_")
            if name not in pending or len(frame) != 6 or not frame.isascii() or not frame.isdigit():
                continue
            last, seen = pending[name]
            index = int(frame)
            if not 1 <= index <= last:
                continue
            if index in seen:
                raise ValueError(f"Duplicate official mask frame {name}/{frame}")
            folder = root / name
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{frame}.jpg"
            with tar.extractfile(entry) as source, path.open("wb") as destination:
                shutil.copyfileobj(source, destination)
            seen.add(index)
            if len(seen) == last:
                (folder / ".verified").write_text(str(last))
                del pending[name]
                print(f"[RGB-Seg masks] {name} | {last} frames", flush=True)
                if not pending:
                    break
    if pending:
        details = ", ".join(f"{name} ({len(seen)}/{last})" for name, (last, seen) in pending.items())
        raise RuntimeError(f"Missing official mask frames in {archive}: {details}")


def rgbseg_model(repo, filename, architecture, duration, shortcut, classes, device, shortcut_a):
    module_name, _, depth = architecture.partition("-")
    spec = spec_from_file_location(f"_ipn_rgbseg_{module_name}", repo / "models" / f"{module_name}.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    if shortcut == "A":
        module.downsample_basic_block = shortcut_a
    scalar = np.core.multiarray.scalar
    allowed = [(scalar, "numpy.core.multiarray.scalar"), (scalar, "numpy._core.multiarray.scalar"),
               np.dtype, *(type(np.dtype(kind)) for kind in ("float32", "float64", "int32", "int64"))]
    with torch.serialization.safe_globals(allowed):
        checkpoint = torch.load(filename, map_location="cpu", weights_only=True)
    if checkpoint["arch"] != architecture:
        raise ValueError(f"{filename} must contain an official {architecture} checkpoint.")
    weights = {name.removeprefix("module."): value for name, value in checkpoint["state_dict"].items()}
    channels, *kernel = weights["conv1.weight"].shape[1:]
    if channels != 4 or weights["fc.weight"].shape[0] != classes:
        raise ValueError(f"{filename} must have 4 RGB+mask input channels and {classes} outputs.")
    model = getattr(module, module_name + depth)(
        sample_size=112, sample_duration=duration, shortcut_type=shortcut, num_classes=classes)
    model.conv1 = nn.Conv3d(4, model.conv1.out_channels, kernel, stride=(1, 2, 2),
                            padding=tuple(size // 2 for size in kernel), bias=False)
    model.load_state_dict(weights, strict=True)
    return model.requires_grad_(False).eval().to(device)


def rgbseg_mask_tensor(path):
    # In upstream ipn_online.py, Normalize is applied separately to the
    # grayscale PIL mask, so its one channel uses the first RGB mean.
    with Image.open(path) as image:
        image = image.convert("L")
        w, h = image.size
        size = (112, int(112 * h / w)) if w < h else (int(112 * w / h), 112)
        if image.size != size:
            image = image.resize(size, Image.Resampling.BILINEAR)
        x, y = (int(round((side - 112) / 2.0)) for side in size)
        mask = np.array(image.crop((x, y, x + 112, y + 112)), copy=True)
    return torch.from_numpy(mask).unsqueeze(0).float().sub_(114.7748)


@torch.inference_mode()
def rgbseg_cache_video(video, rgb_root, mask_root, path, signature, models, device, batch_size, ipn_rgb):
    detector, classifier = models
    frames = np.arange(32, video.frames)
    count = len(frames)
    det = np.empty((count, 2), dtype=np.float32)
    clf = np.zeros((count, classifier.fc.out_features), dtype=np.float32)
    available = np.zeros(count, dtype=np.bool_)
    gate = ipn_rgb.MovingAverage(4, 2)
    start = time.perf_counter()

    @lru_cache(maxsize=batch_size + 31)
    def decode(index):
        rgb = ipn_rgb.image_tensor(rgb_root / video.name / f"{video.name}_{index:06d}.jpg")
        mask = rgbseg_mask_tensor(mask_root / video.name / f"{index:06d}.jpg")
        return torch.cat((rgb, mask), dim=0)

    for offset, limit, pixels in ipn_rgb.rgb_batches(count, batch_size, decode, device.type == "cuda"):
        windows = pixels.to(device, non_blocking=device.type == "cuda").unfold(0, 32, 1).permute(0, 1, 4, 2, 3)
        det[offset:limit] = detector(windows[:, :, -8:].contiguous()).softmax(1).cpu().numpy()
        active = np.array([gate.push(probabilities).argmax() == 1 for probabilities in det[offset:limit]])
        available[offset:limit] = active
        if active.any():
            selected = torch.as_tensor(np.flatnonzero(active), device=device)
            clf[offset:limit][active] = classifier(windows.index_select(0, selected)).softmax(1).cpu().numpy()
        if offset // 1000 != limit // 1000 or limit == count:
            elapsed = time.perf_counter() - start
            print(f"[RGB-Seg] {video.name} {limit}/{count} | {limit/elapsed:.1f} windows/s", flush=True)
    temporary = path.with_name(f"{path.stem}.{uuid4().hex}.part.npz")
    np.savez_compressed(temporary, signature=signature, frame=frames, det=det, clf=clf, available=available)
    temporary.replace(path)


def rgbseg_load_scores(path, video, signature, prepare_scores, classifier_outputs=13):
    with np.load(path, allow_pickle=False) as raw:
        frame, det, clf, available = (raw[key] for key in ("frame", "det", "clf", "available"))
        n = len(frame)
        if (str(raw["signature"]) != signature or not np.array_equal(frame, np.arange(32, video.frames))
                or det.shape != (n, 2) or clf.shape != (n, classifier_outputs) or available.shape != (n,)
                or available.dtype != np.bool_ or not np.isfinite(det).all() or not np.isfinite(clf).all()
                or not np.allclose(det.sum(axis=1), 1, atol=1e-5)
                or not np.allclose(clf[available].sum(axis=1), 1, atol=1e-5)
                or np.any(clf[~available])):
            raise ValueError(f"Invalid RGB-Seg scores in {path}. Move the file aside and rerun.")
    return prepare_scores(frame, det, clf, available)


def rgbseg_align_scores(ns, videos, score_dir, signature, checkpoint, repo, mask_archive, mask_root, batch_size,
                       classifier_outputs=13):
    pending = [v for v in videos if not (score_dir / f"{v.name}.npz").is_file()]
    print(f"[RGB-Seg scores] {len(videos)-len(pending)}/{len(videos)} cached", flush=True)
    if not pending:
        return
    if not torch.cuda.is_available():
        raise RuntimeError("Select a GPU in Colab to generate the missing RGB-Seg scores.")
    work = Path(ns["WORK"])
    ipn_data, ipn_rgb = ns["ipn_data"], ns["ipn_rgb"]
    device = torch.device("cuda")
    specs = ((repo / "report_ipn" / RGBSEG_DETECTOR, "resnetl-10", 8, "A", 2),
             (checkpoint, "resnet-50", 32, "B", classifier_outputs))
    models = [rgbseg_model(repo, *spec, device, ipn_rgb.shortcut_a) for spec in specs]
    if mask_archive is None:
        mask_archive = ipn_data.download(work / "archives" / "segment.tgz", RGBSEG_MASK_ID, b"\x1f\x8b")
    rgbseg_extract_masks(Path(mask_archive), mask_root, pending)
    ns["ensure_original_frames"](pending)
    previous_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    try:
        for video in pending:
            path = score_dir / f"{video.name}.npz"
            while True:
                try:
                    rgbseg_cache_video(video, work / "frames", mask_root, path, signature,
                                       models, device, batch_size, ipn_rgb)
                except torch.OutOfMemoryError:
                    if batch_size == 1:
                        raise
                else:
                    break
                batch_size = max(1, batch_size // 2)
                torch.cuda.empty_cache()
                print(f"[RGB-Seg] CUDA memory retry, batch={batch_size}", flush=True)
    finally:
        torch.backends.cudnn.allow_tf32 = previous_tf32
        del models
        torch.cuda.empty_cache()


def run_rgbseg_ablation(ns, *, checkpoint=None, mask_archive=None, epochs=12, batch_size=16):
    required = ("WORK", "registry", "video_for", "ipn_data", "ipn_rgb", "ensure_original_frames",
                "prepare_scores", "make_decoder", "supervision", "match_events", "score_events", "report",
                "write_json", "write_csv", "BoostGate", "BOOST_WINDOWS", "BOOST_BUDGETS",
                "BOOST_PRIMARY_BUDGET", "boost_inputs", "select_boost_window", "select_weak_fixed_boost",
                "fit_boost_gate", "gate_scores", "threshold_trials", "best_under", "events_for",
                "boost_examples", "report_matched_boost_pairs")
    missing = [name for name in required if name not in ns]
    if missing:
        raise RuntimeError("Load the original notebook's setup, evaluation helpers, and "
                           "section 7 with RUN_ADAPTIVE_BOOST=False. Missing: " + ", ".join(missing))
    if min(epochs, batch_size) < 1:
        raise ValueError("Use positive epoch and batch sizes.")

    split, videos, people = rgbseg_split(ns)
    train, val, test = videos.values()
    work = Path(ns["WORK"])
    ipn_data = ns["ipn_data"]
    repo = ipn_data.get_upstream(work)
    annotations = repo / "annotation_ipnGesture"
    labels = json.loads((annotations / "ipnall_but_None_seg.json").read_text(encoding="utf-8"))["labels"]
    detector_labels = json.loads((annotations / "ipnbinary_seg.json").read_text(encoding="utf-8"))["labels"]
    if tuple(labels) != ipn_data.LABELS or detector_labels != ["D0X", "Gesture"]:
        raise ValueError("RGB+Seg class order differs from the IPN decoder.")
    detector_sha = rgbseg_hash(repo / "report_ipn" / RGBSEG_DETECTOR)
    if detector_sha != RGBSEG_DETECTOR_SHA:
        raise ValueError("The detector differs from the pinned official RGB-Seg detector.")
    if checkpoint is None:
        checkpoint = ipn_data.download(work / "weights" / RGBSEG_CLASSIFIER, RGBSEG_CLASSIFIER_ID)
    checkpoint = Path(checkpoint)
    classifier_sha = rgbseg_hash(checkpoint)
    classifier_outputs = 25 if classifier_sha == RGBSEG_OFFICIAL_25_SHA else len(labels)
    mask_source = (f"official-drive:{RGBSEG_MASK_ID}" if mask_archive is None
                   else f"local-sha256:{rgbseg_hash(Path(mask_archive))}")
    signature = ":".join((RGBSEG_SCORE_VERSION, ipn_data.COMMIT, detector_sha, classifier_sha, mask_source))
    if classifier_outputs == 25:
        signature += ":all25"
    cache_key = sha256(signature.encode()).hexdigest()[:20]
    score_dir = work / "rgbseg_resnet50" / "scores" / cache_key
    score_dir.mkdir(parents=True, exist_ok=True)
    mask_key = sha256(mask_source.encode()).hexdigest()[:20]
    mask_root = work / "rgbseg_resnet50" / "masks" / mask_key
    seed = int(ns.get("SEED", 42))
    budgets = tuple(ns["BOOST_BUDGETS"])
    primary = ns["BOOST_PRIMARY_BUDGET"]
    output_root = Path(ns.get("run_dir") or ns.get("OUTPUT_ROOT") or work / "results")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    output = output_root / f"resnet50_rgbseg_official52_{stamp}_{uuid4().hex[:6]}"
    output.mkdir(parents=True)

    # Score generation uses pixels only. Test scores are opened for evaluation after the lock.
    print(f"[RGB-Seg] {len(train)} fit, {len(val)} validation, {len(test)} official test", flush=True)
    rgbseg_align_scores(ns, train + val + test, score_dir, signature, checkpoint, repo,
                        mask_archive, mask_root, batch_size, classifier_outputs)

    def load_item(video):
        return rgbseg_load_scores(score_dir / f"{video.name}.npz", video, signature,
                                  ns["prepare_scores"], classifier_outputs)

    dev = {v.name: load_item(v) for v in train + val}
    decoders = {v.name: ns["make_decoder"](dev[v.name]) for v in val}
    metric = ns["match_events"]
    val_windows = {w: {v.name: ns["boost_inputs"](dev[v.name], w) for v in val} for w in ns["BOOST_WINDOWS"]}
    window = ns["select_boost_window"](val, val_windows, decoders, metric)
    inputs = {**val_windows[window], **{v.name: ns["boost_inputs"](dev[v.name], window) for v in train}}
    alpha, weak_trials, weak_grid = ns["select_weak_fixed_boost"](val, inputs, decoders, metric)
    trials = {
        "vanilla": ns["threshold_trials"](val, {v.name: inputs[v.name][1] for v in val}, decoders, metric),
        "weak_fixed_boost": weak_trials,
    }
    weights, histories, fitted = {}, {}, {}
    for method in RGBSEG_METHODS[2:]:
        print(f"[head] fitting {method} on ResNet-50 RGB-Seg training scores", flush=True)
        model, histories[method], fitted[method] = ns["fit_boost_gate"](
            train, dev, inputs, ns["supervision"], seed, epochs, ranked=method == "ranked_boost")
        weights[method] = model.state_dict()
        confidence = {v.name: ns["gate_scores"](model, inputs[v.name])[0] for v in val}
        trials[method] = ns["threshold_trials"](val, confidence, decoders, metric)
    picks = {method: {str(b): ns["best_under"](trials[method], b) for b in budgets} for method in RGBSEG_METHODS}
    head_path = output / "heads.pt"
    torch.save(weights, head_path)
    lock_path = output / "lock.json"
    ns["write_json"](lock_path, {
        "classifier": RGBSEG_CLASSIFIER, "classifier_sha256": classifier_sha, "detector_sha256": detector_sha,
        "classifier_outputs": classifier_outputs, "reference_labels": labels,
        "classifier_labels": labels + [None] * (classifier_outputs - len(labels)), "detector_labels": detector_labels,
        "score_signature": signature, "score_dir": str(score_dir), "heads_sha256": rgbseg_hash(head_path),
        "split": split, "subjects": {role: sorted(ids) for role, ids in people.items()},
        "seed": seed, "epochs": epochs, "window": window, "weak_fixed_coefficient": alpha,
        "weak_fixed_validation_grid": weak_grid, "primary_validation_budget": primary,
        "budgets": list(budgets), "fitted_frames": fitted, "validation_picks": picks,
    })
    ns["write_json"](output / "head_training.json", histories)
    print(f"[lock] {lock_path} | window={window} | weak alpha={alpha:g}", flush=True)
    for method in RGBSEG_METHODS:
        pick = picks[method][str(primary)]
        print(f"[val] {method} | threshold {pick['threshold']:.4f} | {pick['false_per_min']:.2f} FP/min", flush=True)

    lock = json.loads(lock_path.read_text())
    if lock["heads_sha256"] != rgbseg_hash(head_path) or lock["score_signature"] != signature:
        raise RuntimeError("The saved lock no longer matches the heads or RGB-Seg score cache.")
    models = {}
    for method, state in torch.load(head_path, map_location="cpu", weights_only=True).items():
        model = ns["BoostGate"]()
        model.load_state_dict(state)
        models[method] = model.eval()
    test_items = {v.name: load_item(v) for v in test}
    test_decoders = {name: ns["make_decoder"](item) for name, item in test_items.items()}
    scores = {method: {} for method in RGBSEG_METHODS}
    paired = []
    for v in test:
        item = test_items[v.name]
        prepared = ns["boost_inputs"](item, lock["window"])
        _, margin, bonus, _ = prepared
        scores["vanilla"][v.name] = margin
        scores["weak_fixed_boost"][v.name] = margin + lock["weak_fixed_coefficient"] * bonus
        learned, learned_alpha = ns["gate_scores"](models["learned_boost"], prepared)
        ranked, ranked_alpha = ns["gate_scores"](models["ranked_boost"], prepared)
        scores["learned_boost"][v.name], scores["ranked_boost"][v.name] = learned, ranked
        examples, eligible = ns["boost_examples"](v, item, prepared, ns["supervision"])
        paired.append((examples, learned_alpha[eligible], ranked_alpha[eligible]))
    rows, emitted = [], {}
    for budget in lock["budgets"]:
        for method in RGBSEG_METHODS:
            threshold = lock["validation_picks"][method][str(budget)]["threshold"]
            events = ns["events_for"](test, scores[method], test_decoders, threshold)
            emitted[f"{method}/budget_{budget:g}"] = events
            rows.append({"method": method, "validation_budget_per_min": budget, "threshold": threshold,
                         **ns["score_events"](test, events)})
    ns["report"](output, "resnet50_rgbseg_official52", test, test_items, rows, emitted)
    ns["report_matched_boost_pairs"](ns, output, paired, lock["weak_fixed_coefficient"], seed)
    print(f"[cache] {score_dir}\n[results] {output}", flush=True)
    return output, rows, lock


if __name__ == "__main__":
    rgbseg_output, rgbseg_rows, rgbseg_lock = run_rgbseg_ablation(
        globals(), checkpoint=globals().get("RGBSEG_CHECKPOINT_PATH"),
        mask_archive=globals().get("RGBSEG_MASK_ARCHIVE_PATH"),
        epochs=int(globals().get("RGBSEG_HEAD_EPOCHS", 12)),
        batch_size=int(globals().get("RGBSEG_BATCH_SIZE", 16)),
    )
