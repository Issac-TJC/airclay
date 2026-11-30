"""Replace section 5 with a full IPN TD-Net ranked-boost ablation."""

from collections import deque
from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from uuid import uuid4

import numpy as np
import torch


TD_RANKED_REVISION = "312bef8fc44d8e070f05e7cfcc6db5f68cd71a68"
TD_RANKED_SOURCE_HASHES = {
    "TD_Net.py": "dac1001080f9f59eea77a6b5a9c9c2d4f81ab327e2035cdfc686e8f64b0b9cdf",
    "module.py": "7ce661055ca4b4331581ebe19d5f1c27512ed9ca6ba0fb39560f9c6675b34cc6",
}
TD_RANKED_METHODS = ("weak_fixed_boost", "learned_boost", "ranked_boost")
TD_RGB_FROZEN = "rgb_ranked_frozen"
TD_RGB_RECALIBRATED = "rgb_ranked_recalibrated"
TD_LANDMARK_PACKAGES = ("numpy==1.26.4", "mediapipe==0.10.21",
                        "opencv-contrib-python==4.11.0.86", "jax==0.7.1", "jaxlib==0.7.1",
                        "scipy==1.17.1", "protobuf==4.25.9")
TD_OPENCV_LIBRARY_ERRORS = ("libGL.so.1", "libGLX.so.0", "libGLdispatch.so.0",
                            "libgthread-2.0.so.0", "libglib-2.0.so.0")


def td_ranked_hash(path):
    with path.open("rb") as file:
        return sha256(file.read()).hexdigest()


def td_ranked_visible_run(command, *, env=None):
    # Colab may hide output written by children directly to kernel fds.
    tail = deque(maxlen=80)
    with subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors="replace", bufsize=1) as process:
        for line in process.stdout:
            tail.append(line)
            print(line, end="", flush=True)
        status = process.wait()
    if status:
        raise subprocess.CalledProcessError(status, command, output="".join(tail))


def td_ranked_download(url, path, expected):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temporary = path.with_suffix(".part")
        td_ranked_visible_run(["curl", "-fLsS", "--retry", "2", "--max-time", "180",
                               "-o", str(temporary), url])
        if td_ranked_hash(temporary) != expected:
            raise ValueError(f"SHA-256 mismatch for {path.name}")
        temporary.replace(path)
    if td_ranked_hash(path) != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")


def td_ranked_vision_env(work):
    mpl_cache = work / "landmark_mpl_cache"
    mpl_cache.mkdir(exist_ok=True)
    env = {**os.environ, "MPLCONFIGDIR": str(mpl_cache), "MPLBACKEND": "Agg"}
    if sys.platform == "linux" and not env.get("DISPLAY"):
        env.setdefault("EGL_PLATFORM", "surfaceless")
    return env


def td_ranked_landmark_python(work, asset):
    environments = (work / "landmark_env_py312", work / "landmark_env_py312_managed")
    ready = ".hand_landmarker_ready"
    for env in environments:
        python = env / "bin" / "python"
        if (env / ready).is_file() and python.is_file():
            return python

    print("[TD-Net landmarks] Checking isolated Python 3.12 + MediaPipe", flush=True)
    bootstrap = work / "tdnet_uv_bootstrap"
    uv = bootstrap / "bin" / "uv"
    if not uv.is_file():
        td_ranked_visible_run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
                               "--only-binary=:all:", "--target", str(bootstrap), "uv==0.9.28"])
    uv_env = {**os.environ, "UV_CACHE_DIR": str(work / "tdnet_uv_cache"),
              "UV_PYTHON_INSTALL_DIR": str(work / "tdnet_python")}
    vision_env = td_ranked_vision_env(work)
    version_check = (
        "import sys\n"
        "print('[TD-Net landmarks] Interpreter:', sys.executable, sys.version.split()[0], flush=True)\n"
        "if sys.version_info[:2] != (3, 12):\n"
        "    raise RuntimeError('Expected Python 3.12 in the landmark worker')\n"
    )
    smoke = (
        "import sys, cv2, mediapipe as mp, numpy as np\n"
        "options = mp.tasks.vision.HandLandmarkerOptions(\n"
        "    base_options=mp.tasks.BaseOptions(model_asset_path=sys.argv[1],\n"
        "        delegate=mp.tasks.BaseOptions.Delegate.CPU),\n"
        "    running_mode=mp.tasks.vision.RunningMode.VIDEO)\n"
        "image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.zeros((64, 64, 3), dtype=np.uint8))\n"
        "with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:\n"
        "    detector.detect_for_video(image, 0)\n"
        "print('[TD-Net landmarks] HandLandmarker ready | MediaPipe', mp.__version__)\n"
    )
    for i, env in enumerate(environments):
        python = env / "bin" / "python"
        system_python = shutil.which("python3.12") if i == 0 else None
        try:
            if not python.is_file():
                command = [str(uv), "venv", "--allow-existing", "--python", system_python or "3.12"]
                if not system_python:
                    command.append("--managed-python")
                td_ranked_visible_run([*command, str(env)], env=uv_env)
            td_ranked_visible_run([str(python), "-I", "-c", version_check])
            install = [str(uv), "pip", "install", "--only-binary=:all:", "--python", str(python)]
            # Keep one OpenCV distribution in the environment on resumed attempts.
            if list(env.glob("lib/python*/site-packages/opencv_contrib_python_headless-*.dist-info")):
                td_ranked_visible_run([str(uv), "pip", "uninstall", "--python", str(python),
                                       "opencv-contrib-python-headless"], env=uv_env)
            td_ranked_visible_run([*install, *TD_LANDMARK_PACKAGES], env=uv_env)
            check = [str(python), "-I", "-u", "-c", smoke, str(asset)]
            try:
                td_ranked_visible_run(check, env=vision_env)
            except subprocess.CalledProcessError as exc:
                if not any(library in (exc.output or "") for library in TD_OPENCV_LIBRARY_ERRORS):
                    raise
                print("[TD-Net landmarks] Retrying with headless OpenCV 4.11", flush=True)
                td_ranked_visible_run([str(uv), "pip", "uninstall", "--python", str(python),
                                       "opencv-contrib-python"], env=uv_env)
                td_ranked_visible_run([*install, "opencv-contrib-python-headless==4.11.0.86"], env=uv_env)
                td_ranked_visible_run(check, env=vision_env)
        except subprocess.CalledProcessError as exc:
            if i == 0:
                print("[TD-Net landmarks] Retrying in a separate uv-managed Python 3.12 environment", flush=True)
                continue
            raise RuntimeError(f"HandLandmarker setup failed in {env}. Child output:\n{exc.output}") from exc
        (env / ready).touch()
        return python


def td_ranked_landmarks(ns, work, videos, workers, jobs_path):
    landmark_dir = work / "landmarks"
    landmark_dir.mkdir(exist_ok=True)
    missing = [v for v in videos if not (landmark_dir / f"{v.name}.npz").is_file()]
    print(f"[TD-Net landmarks] {len(videos) - len(missing)}/{len(videos)} cached", flush=True)
    if missing:
        asset = work / "assets" / "hand_landmarker.task"
        td_ranked_download("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                           "hand_landmarker/float16/1/hand_landmarker.task", asset,
                           "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1")
        python = td_ranked_landmark_python(work, asset)
        ns["ensure_original_frames"](missing)
        ns["write_json"](jobs_path, [{"video": v.name, "frames": v.frames - 1} for v in missing])
        td_ranked_visible_run([str(python), "-I", "-u", str(work / "ipn_frozen_runtime" / "extract.py"),
                               "--jobs", str(jobs_path), "--frames", str(work / "frames"), "--task", str(asset),
                               "--output", str(landmark_dir), "--workers", str(workers)],
                              env=td_ranked_vision_env(work))
    return landmark_dir


def td_ranked_net(work, device):
    code_dir = work / "tdnet"
    for name, digest in TD_RANKED_SOURCE_HASHES.items():
        td_ranked_download(f"https://raw.githubusercontent.com/KhanhNgoDuy/DDNet/{TD_RANKED_REVISION}/model/{name}",
                           code_dir / "model" / name, digest)
    (code_dir / "model" / "__init__.py").touch()
    for directory in (work, work / "src", code_dir):
        if str(directory) not in sys.path:
            sys.path.insert(0, str(directory))
    from model.TD_Net import TDNet
    from ipn_frozen_runtime import td_learn

    model = TDNet(n_joints=42, joint_dims=3, feat_dims=861, n_filters=16,
                  n_frame=td_learn.WINDOW, n_classes=14, drop_rate=.5).to(device)
    return model, td_learn


def td_ranked_legacy_checkpoint(base, root, protocol):
    paths = [base / scope / "tdnet_protocol.json" for scope in ("tdnet_all", "tdnet_sample")]
    paths += sorted(root.rglob("tdnet_*/tdnet_protocol.json"),
                    key=lambda path: path.stat().st_mtime_ns, reverse=True)
    for path in dict.fromkeys(paths):
        weights = path.with_name("tdnet.pt")
        if path.is_file() and weights.is_file():
            old = json.loads(path.read_text())
            if all(old.get(k) == v for k, v in protocol.items()):
                return weights
    return None


def td_ranked_load_landmarks(td_learn, root, video):
    with np.load(root / f"{video.name}.npz", allow_pickle=False) as raw:
        count = len(raw["pose"])
    if count not in (video.frames - 1, video.frames):
        raise ValueError(f"Landmark timeline does not match {video.name}")
    return td_learn.load_video(root, replace(video, frames=count))


def td_ranked_score(ns, video, score_dir, model, td_learn, landmark_dir):
    path = score_dir / f"{video.name}.npz"
    frames = np.arange(32, video.frames)
    if not path.is_file():
        if model is None:
            raise FileNotFoundError(f"TD-Net score cache disappeared: {path}")
        loaded = td_ranked_load_landmarks(td_learn, landmark_dir, video)
        logits, _ = td_learn.score(model, "tdnet", loaded, 256)
        offset = 32 - td_learn.WINDOW
        probability = logits[offset:offset + len(frames)].softmax(1).numpy()
        if probability.shape != (len(frames), 14) or not np.isfinite(probability).all():
            raise ValueError(f"Invalid generated TD-Net scores for {video.name}")
        temp = path.with_suffix(".part.npz")
        np.savez_compressed(temp, frame=frames, probability=probability)
        temp.replace(path)
        print(f"[TD-Net scores] cached {video.name}", flush=True)
    with np.load(path, allow_pickle=False) as raw:
        probability = raw["probability"]
        if (not np.array_equal(raw["frame"], frames) or probability.shape != (len(frames), 14)
                or not np.isfinite(probability).all()):
            raise ValueError(f"Invalid cached TD-Net scores for {video.name}: {path}")
    active = probability.argmax(axis=1) != 0
    commands = probability[:, 1:]
    conditional = commands / commands.sum(axis=1, keepdims=True).clip(min=1e-8)
    activity = np.column_stack((probability[:, 0], 1 - probability[:, 0]))
    return ns["prepare_scores"](frames, activity, conditional, active)


def td_ranked_rgb_checkpoint(ns, split, root):
    explicit = ns.get("TDNET_RGB_RANKED_DIR")
    recent = ns.get("boost_output")
    if explicit:
        source = Path(explicit)
    elif recent and (Path(recent) / "ranked_head.pt").is_file():
        source = Path(recent)
    else:
        found = list(root.rglob("ranked_boost_official52_*/ranked_head.pt"))
        source = max(found, key=lambda path: path.stat().st_mtime_ns).parent if found else None
    if source is None:
        print("[RGB transfer] No saved RGB ranked checkpoint. Running the three TD-Net ablations.", flush=True)
        return None, None
    lock = json.loads((source / "lock.json").read_text())
    path = source / "ranked_head.pt"
    if (lock["split"] != split or lock["score_signature"] != ns["registry"]["signature"]
            or td_ranked_hash(path) != lock["pairwise_training"]["ranked_weights_sha256"]):
        raise ValueError(f"RGB ranked checkpoint or protocol does not match: {source}")
    head = ns["BoostGate"]()
    head.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    print(f"[RGB transfer] Using {path}", flush=True)
    return head.eval(), lock


def run_tdnet_ranked_colab(ns, td_epochs=12, head_epochs=12, workers=4):
    required = ("WORK", "registry", "video_for", "prepare_scores", "ensure_original_frames", "report",
                "write_json", "write_csv", "supervision", "make_decoder", "match_events",
                "score_events", "BOOST_WINDOWS", "BOOST_BUDGETS", "BoostGate", "boost_inputs",
                "select_boost_window", "select_weak_fixed_boost", "fit_boost_gate", "gate_scores",
                "threshold_trials", "best_under", "events_for", "boost_examples", "report_matched_boost_pairs")
    missing = [name for name in required if name not in ns]
    if missing:
        raise RuntimeError("Run the original notebook setup and load ipn_adaptive_boost_pilot.py "
                           "with RUN_ADAPTIVE_BOOST=False to define helpers. Missing: " + ", ".join(missing))
    if min(td_epochs, head_epochs, workers) < 1:
        raise ValueError("Epoch and worker counts must be positive.")
    work = Path(ns["WORK"])
    registry = ns["registry"]
    profile = registry["development_profiles"]["expanded"]
    split = {"train": profile["train"], "val": profile["val"], "test": registry["official_test"]}
    if tuple(map(len, split.values())) != (12, 6, 52) or len({name for group in split.values() for name in group}) != 70:
        raise ValueError("Expected 12 train, 6 calibration and all 52 official test videos.")
    train, val, test = ([ns["video_for"](name) for name in names] for names in split.values())
    people = [{v.subject for v in videos} for videos in (train, val, test)]
    if len(people[2]) != 13 or any(a & b for i, a in enumerate(people) for b in people[i+1:]):
        raise ValueError("Expected disjoint participants and all 13 official test subjects.")
    root = Path(ns.get("OUTPUT_ROOT") or work / "results")
    base = Path(ns.get("run_dir") or root)
    rgb_head, rgb_lock = td_ranked_rgb_checkpoint(ns, split, root)
    seed = int(ns.get("SEED", 42))
    device = torch.device(ns.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
    batch_size = 128 if device.type == "cuda" else 64
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    output = base / f"tdnet_ranked_{stamp}_{uuid4().hex[:6]}"
    output.mkdir(parents=True)
    protocol = {"source_revision": TD_RANKED_REVISION, "train": split["train"], "val": split["val"],
                "tdnet_epochs": td_epochs, "seed": seed}
    cache_key = sha256(json.dumps([registry["signature"], protocol], sort_keys=True).encode()).hexdigest()[:16]
    reusable = work / "tdnet_ranked_cache" / cache_key
    reusable.mkdir(parents=True, exist_ok=True)
    checkpoint = reusable / "tdnet.pt"
    model = td_learn = landmark_dir = None

    if not checkpoint.is_file():
        checkpoint = td_ranked_legacy_checkpoint(base, root, protocol) or checkpoint
    if not checkpoint.is_file():
        landmark_dir = td_ranked_landmarks(ns, work, train + val + test, workers, output / "landmark_jobs.json")
        torch.manual_seed(seed)
        model, td_learn = td_ranked_net(work, device)
        data = {v.name: td_ranked_load_landmarks(td_learn, landmark_dir, v) for v in train + val}
        history = td_learn.train_model(model, "tdnet", data, train, val, td_epochs, batch_size, 4)
        del data
        temporary = checkpoint.with_suffix(".part.pt")
        torch.save({k: t.detach().cpu() for k, t in model.state_dict().items()}, temporary)
        temporary.replace(checkpoint)
        ns["write_json"](output / "tdnet_training.json", history)
    print(f"[TD-Net] Frozen classifier {checkpoint}", flush=True)
    checkpoint_hash = td_ranked_hash(checkpoint)
    score_dir = reusable / f"scores_aligned_v1_{checkpoint_hash[:16]}"
    score_dir.mkdir(exist_ok=True)
    missing_scores = [v for v in train + val + test if not (score_dir / f"{v.name}.npz").is_file()]
    print(f"[TD-Net scores] {70 - len(missing_scores)}/70 cached", flush=True)
    if missing_scores and model is None:
        landmark_dir = td_ranked_landmarks(ns, work, missing_scores, workers, output / "landmark_jobs.json")
        model, td_learn = td_ranked_net(work, device)
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    if model is not None:
        model.requires_grad_(False).eval()

    dev = {v.name: td_ranked_score(ns, v, score_dir, model, td_learn, landmark_dir) for v in train + val}
    decoders = {v.name: ns["make_decoder"](dev[v.name]) for v in val}
    metric = ns["match_events"]
    val_windows = {w: {v.name: ns["boost_inputs"](dev[v.name], w) for v in val} for w in ns["BOOST_WINDOWS"]}
    window = ns["select_boost_window"](val, val_windows, decoders, metric)
    inputs = {**val_windows[window], **{v.name: ns["boost_inputs"](dev[v.name], window) for v in train}}
    alpha, weak_trials, _ = ns["select_weak_fixed_boost"](val, inputs, decoders, metric)
    models, histories = {}, {}
    budgets = ns["BOOST_BUDGETS"]
    picks = {"weak_fixed_boost": {str(b): ns["best_under"](weak_trials, b) for b in budgets}}
    for method in TD_RANKED_METHODS[1:]:
        print(f"[head] fitting {method} on TD-Net scores", flush=True)
        head, history, _ = ns["fit_boost_gate"](train, dev, inputs, ns["supervision"], seed, head_epochs,
                                               ranked=method == "ranked_boost")
        models[method], histories[method] = head.requires_grad_(False).eval(), history
        scores = {v.name: ns["gate_scores"](head, inputs[v.name])[0] for v in val}
        trials = ns["threshold_trials"](val, scores, decoders, metric)
        picks[method] = {str(b): ns["best_under"](trials, b) for b in budgets}
    rgb_window = None
    if rgb_head is not None:
        rgb_window = rgb_lock["window"]
        scores = {v.name: ns["gate_scores"](rgb_head, ns["boost_inputs"](dev[v.name], rgb_window))[0] for v in val}
        trials = ns["threshold_trials"](val, scores, decoders, metric)
        picks[TD_RGB_FROZEN] = {
            str(b): {"threshold": rgb_lock["validation_picks"]["ranked_boost"][str(b)]["threshold"]} for b in budgets
        }
        picks[TD_RGB_RECALIBRATED] = {str(b): ns["best_under"](trials, b) for b in budgets}
    head_path = output / "heads.pt"
    torch.save({name: head.state_dict() for name, head in models.items()}, head_path)
    ns["write_json"](output / "head_training.json", histories)
    lock_path = output / "lock.json"
    ns["write_json"](lock_path, {"classifier": protocol, "classifier_sha256": checkpoint_hash,
                                  "heads_sha256": td_ranked_hash(head_path), "rgb_signature": registry["signature"],
                                  "split": split, "head_epochs": head_epochs, "window": window, "weak_alpha": alpha,
                                  "rgb_window": rgb_window, "rgb_head_sha256": (
                                      rgb_lock["pairwise_training"]["ranked_weights_sha256"] if rgb_lock else None),
                                  "validation_picks": picks, "budgets": list(budgets)})
    lock = json.loads(lock_path.read_text())
    print(f"[lock] {lock_path}", flush=True)
    test_items, test_decoders = {}, {}
    scores = {method: {} for method in lock["validation_picks"]}
    matched_rows = []
    for v in test:
        item = td_ranked_score(ns, v, score_dir, model, td_learn, landmark_dir)
        test_items[v.name], test_decoders[v.name] = item, ns["make_decoder"](item)
        prepared = ns["boost_inputs"](item, lock["window"])
        _, margin, bonus, _ = prepared
        scores["weak_fixed_boost"][v.name] = margin + lock["weak_alpha"] * bonus
        old_score, old_share = ns["gate_scores"](models["learned_boost"], prepared)
        new_score, new_share = ns["gate_scores"](models["ranked_boost"], prepared)
        scores["learned_boost"][v.name] = old_score
        scores["ranked_boost"][v.name] = new_score
        values, eligible = ns["boost_examples"](v, item, prepared, ns["supervision"])
        matched_rows.append((values, old_share[eligible], new_share[eligible]))
        if rgb_head is not None:
            rgb_score, _ = ns["gate_scores"](rgb_head, ns["boost_inputs"](item, lock["rgb_window"]))
            scores[TD_RGB_FROZEN][v.name] = rgb_score
            scores[TD_RGB_RECALIBRATED][v.name] = rgb_score
    rows, emitted = [], {}
    for budget in lock["budgets"]:
        for method, values in scores.items():
            threshold = lock["validation_picks"][method][str(budget)]["threshold"]
            events = ns["events_for"](test, values, test_decoders, threshold)
            emitted[f"{method}/budget_{budget:g}"] = events
            rows.append({"method": method, "validation_budget_per_min": budget, "threshold": threshold,
                         **ns["score_events"](test, events)})
    ns["report"](output, "tdnet_official52_ranked_boost", test, test_items, rows, emitted)
    ns["report_matched_boost_pairs"](ns, output, matched_rows, lock["weak_alpha"], seed)
    return output, rows


if __name__ == "__main__" and globals().get("RUN_TDNET_RANKED", True):
    TDNET_SCOPE = "off"  # Avoid labeling a previous TCN run as the new result in older notebooks.
    td_ranked_output, td_ranked_rows = run_tdnet_ranked_colab(
        globals(), td_epochs=globals().get("TDNET_EPOCHS", 12),
        head_epochs=globals().get("TDNET_HEAD_EPOCHS", 12),
        workers=globals().get("LANDMARK_WORKERS", 4),
    )
