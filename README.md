# AirClay

AirClay uses an RGB webcam and MediaPipe landmarks to control a mesh in Blender.
The dominant hand sculpts, the other hand orbits the view, and a two-hand pinch
changes the brush radius. Rules, MLP, GRU, causal TCN, and the GRU boost variants share the same Blender controls.
MediaPipe is a fixed front end; the trained models classify interaction intent.

## Setup and quick start

Run commands from the repository root. The development setup uses Python 3.12,
macOS Apple Silicon, and Blender 5.2. Other platforms have not been verified.

```bash
AIRCLAY_PYTHON="$(command -v python3.12)" bash scripts/bootstrap.sh
.venv/bin/airclay doctor
```

The bootstrap script installs `requirements.lock`, the command launcher, and the
landmark model. Set `AIRCLAY_PYTHON` to your Python 3.12 executable; the script's
fallback path belongs to the original development machine. `doctor` checks
packages, paths, and the UDP port without opening the camera.

Start Blender in one terminal and tracking in another:

```bash
bash scripts/start_blender.sh
```

```bash
.venv/bin/airclay track --backend rules
```

The launcher uses the macOS Steam Blender path by default. Set `AIRCLAY_BLENDER`
to a different executable if needed. It opens a fresh scene, creates a clay sphere,
and starts the receiver. Controls are in **N > AirClay**. Press Q in the camera
window to stop tracking, or Esc in Blender to stop receiving. On macOS, grant
camera access to the terminal used to launch the tracker.

For a camera-free demonstration, replace `track` with:

```bash
.venv/bin/airclay simulate
```

This sends a roughly 13-second sequence with two sculpt edits, orbit, and brush
resize. Use **Create clay sphere** for a new target before repeating it.

## Compare the trained backends in Blender

With the receiver running, use one tracker at a time. These commands use the
seed-42 checkpoints from the GRU and TCN handoffs and the same drag directions:

```bash
GRU=runs/received/issac_20261023/airclay-B-to-AE-20261023/evidence/b_v2_20261023/gru_seed42/best.pt
TCN=runs/received/caleb_20261023/runs/midterm/tcn/seed42/best.pt

.venv/bin/airclay track --backend gru-boost --checkpoint "$GRU" --mirror --orbit-direction surface
.venv/bin/airclay track --backend tcn --checkpoint "$TCN" --mirror --orbit-direction surface
```

For a plain GRU comparison, use `--backend gru` with the same GRU checkpoint.
To compare identical hand motion, replace `track` with `replay data/p01_s01`.
The weak boost uses the experiment 2 calibration for the GRU checkpoint and the
threshold selected with a validation budget of one false trigger per minute. It gates the start of
a gesture. The controller then follows the drag and commits on release.

The `gru-learned-boost` and `gru-ranked-boost` backends also require a trained
AirClay trigger head. When those weights are available, supply `--boost-lock`
for the matching `lock.json`. The loader looks beside it for `learned_head.pt`
or `ranked_head.pt`. Use `--boost-head` to override that path. Future runs of
`scripts/airclay_gru_boost.py` export both heads with their method and calibration
digest. The archived AirClay experiments include the calibration but omit the
head weights.

## Record and present a demo

Start the usual camera tracker with your chosen backend, mirror and orbit settings.
The sculpting preview has a **Record [R]** button for every backend. Click it
or press **R** with the preview focused. AirClay opens a separate Blender window
with a fresh clay sphere and counts down three seconds after the scene is ready.
Open your hands to arm the controller, then perform your gestures. Click **Stop**
or press **R** again to save and return to live tracking. **Q** saves an active
take and exits tracking. Each take has a new directory under `runs/demos/`.

The terminal prints a ready-to-copy command for that specific take. For example,
from the repository root:

```bash
.venv/bin/airclay replay "runs/demos/<take-name>/camera.mp4"
```

Playback opens Blender and the annotated camera video together, labels the window
**Replay**, and leaves the final clay visible. It works offline with the webcam
disconnected and the model checkpoint unavailable. The take contains the camera
preview (including the chosen mirror, landmarks and current mode), its frame timestamps
in `demo.json`, and changes to the actual Blender mesh, view and brush in
`scene.sqlite`. Copy **the entire directory** to move a take. Timing comes from
the recorded timestamps. A standalone video player only shows the MP4.

On macOS the demo launcher detects the Applications and Steam Blender installs.
Use `AIRCLAY_BLENDER` to select another executable. Replay a take once on the
presentation machine before showing it.

## Controls

Right is the default dominant hand. Open both hands to arm the controller on
connection and after each operation. For a front-facing camera, run
`.venv/bin/airclay track --backend rules --mirror` to move the brush right
when you move your hand right. This mirrors the camera preview and Blender
controls together. The default uses the source orientation. `replay` and
`record` also accept `--mirror`. Recordings store the original footage and landmarks.

| Action | Gesture or control |
|---|---|
| Position the brush | Move the dominant index finger |
| Sculpt | Pinch the dominant hand, wait about 0.2 s, then move; release to commit |
| Orbit the view | Pinch and move the other hand. With **Move surface**, the visible surface follows the drag |
| Resize the brush | Pinch both hands within about 0.2 s, then move them apart or together |
| Undo / redo | AirClay panel, or Ctrl/Cmd+Z and Shift+Ctrl/Cmd+Z while receiving |
| Save | Blender File > Save As |

In **N > AirClay > Orbit direction**, choose **Move surface** (default) or
**Move viewpoint** to look around the clay toward your hand's movement.
The selection takes effect on the next pinch. You can also start the tracker
with `--orbit-direction surface` or `--orbit-direction camera` alongside `--mirror`.

Modes are exclusive and stay locked until release. A missing required hand pauses
the operation; 300 ms of sustained loss or stream timeout cancels the unfinished
edit. Sculpting follows a fixed view plane. Rotate the view before editing from
another direction. Orbit changes the view, and resize changes brush radius.

The default sphere has 10,242 vertices and radius 1. Brush radius is 0.08–0.60,
maximum displacement per sculpt operation is 0.5, and history holds 30 operations.
Repeated large edits can stretch the mesh; the sculpt tool has no remeshing.

## Optional previews

Use one of these configurations with the same Blender receiver:

```bash
.venv/bin/airclay --config configs/hover.json track --backend rules
.venv/bin/airclay --config configs/hands.json track --backend rules
```

Run one tracker at a time. Both configurations also support `simulate` and
`replay <recording>`.

- **hover2d:** ten surface candidates, with Left blue and Right orange.
  T/I/M/R/P identify the fingers. Dashed circles indicate the first visible surface
  under each fingertip; they do not indicate contact. Missing or out-of-frame
  fingertips and stream timeouts hide the markers.
- **hand_preview:** a 21-joint skeleton drives Smooth blue hand (default),
  Realistic skin, or Simple joints. OPEN/PINCH/LOST reports pose only. Display depth
  is manual, and **Flip hand front/back** changes local depth without changing
  screen position or hand identity.

These UDP v2 profiles bypass intent classification. The separate **Plastic
collision (experimental)** switch can enable fingertip deformation in hand
preview; it is off by default and uses a manual collision plane. See
[protocol](docs/PROTOCOL_V2.md), [hand preview](docs/HAND_PREVIEW.md), and
[plasticity](docs/PLASTICITY.md) for details. Restart the tracker when changing
protocol or profile; each change requires a new session.

## Record and review data

Follow the [recording guide](data/README.md). For data that can be filtered later:

```bash
.venv/bin/airclay --config configs/record_raw.json record \
  --subject p01 --session s01 --guided --video --output data
```

This disables application-level EMA while retaining MediaPipe's internal
processing. Use unique subject/session IDs. The instruction window must be
completed before capture starts. Guided recording defaults to 20 rounds of
sculpt, orbit, and resize, followed by two minutes of natural movement. At each
pause, R retries the round and N accepts it. Q/Esc discards the entire current
recording; a complete run saves automatically. Add `--interact` to drive Blender
from the same camera stream. Retrying a recording round does not undo Blender edits.

Review reference video and edit labels with:

```bash
.venv/bin/airclay review data/p01_s01 data/p01_s02
.venv/bin/airclay annotate data/p01_s01
```

The reviewer plays each round using landmark timestamps. Space pauses, N/P changes
round, R repeats, A/D steps frames, +/- changes speed, and Tab changes session.
F saves an issue marker in `human_review_flags.jsonl`; it does not change labels or
verification. The annotator uses I/O to select an interval, 0–3 for
idle/sculpt/orbit/resize, V to toggle verification, and S to save with a backup.
Prompt labels need human review before training or evaluation.

New capture keeps the camera's original orientation (`mirrored=false`). Check
physical Left/Right in the preview before recording. Dominant-hand settings assign
control roles; they do not swap identities. Existing recordings are not converted.

## Shared data and experiments

The v1 handoff contains six reviewed sessions from three participants (59,913
frames). It has no formal split. The pilot plans five participants, two sessions
each, with a shared 3/1/1 subject split. See the [handoff guide](docs/DATA_HANDOFF.md)
for the separate archives and NumPy interface, and the
[experiment protocol](docs/EXPERIMENTS.md) for labels and metrics.

Once all five participants are available, create a split and train the baselines:

```bash
.venv/bin/airclay split data --output data/split.json --seed 42
.venv/bin/airclay train --model gru --split data/split.json --output runs/gru_seed42
.venv/bin/airclay train --model mlp --split data/split.json --output runs/mlp_seed42
```

**Training and evaluation use the coordinates stored in each recording. They do
not add EMA.** Preserve raw recordings and derive filter variants later. An EMA
comparison requires consistent offline and online preprocessing before these runs.
The split command reads immediate session folders; for extracted handoff data, use
`data/processed/airclay-v1/data` as the data root. All backends must use the same split.

Defaults are CPU, a 24-frame window, at most 50 epochs, and validation Macro-F1 early
stopping. The GRU has two 128-unit layers; the MLP uses the last frame's 135 static
features. The learned backends wait for a full window before predicting. Repeat
training with seeds 43 and 44 for the planned comparison. `--allow-small` permits a
three-person smoke split; it is not the planned pilot split.

```bash
.venv/bin/airclay evaluate --backend rules --split data/split.json --output runs/eval_rules
.venv/bin/airclay evaluate --backend gru --checkpoint runs/gru_seed42/best.pt --split data/split.json --output runs/eval_gru
.venv/bin/airclay evaluate --backend mlp --checkpoint runs/mlp_seed42/best.pt --split data/split.json --output runs/eval_mlp
.venv/bin/airclay track --backend gru --checkpoint runs/gru_seed42/best.pt
.venv/bin/airclay replay data/p01_s01 --backend rules
```

Evaluation writes `metrics.json` and `confusion.png`. Tune with `--partition val`;
the default is test. Learned backends require a compatible checkpoint. Replay uses
recorded landmarks and source timing; it does not rerun MediaPipe or add smoothing.

## Packaging and reference

```bash
.venv/bin/python scripts/package_addon.py
```

Install `dist/airclay_blender.zip` through Blender's **Install from Disk**. The
launcher loads the add-on temporarily without changing preferences. Camera and
training dependencies stay in the external environment.

Put global configuration before the subcommand:
`airclay --config configs/my_config.json track`. Overrides merge with
`configs/default.json`. The local receiver reads that default file; the packaged
add-on uses built-in defaults. Dependencies are pinned in `requirements.lock`;
model source and checksum are in `assets/model_manifest.json`.

- [Implementation](docs/PLAN.md): data flow, features, controller, and geometry.
- [Roadmap](docs/IMPLEMENTATION_CHECKLIST.md): current status and future milestones.
- [Validation record](docs/VALIDATION.md): available evidence and pending checks.
