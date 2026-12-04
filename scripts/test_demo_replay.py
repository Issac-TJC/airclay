"""Exercise Record/Stop and MP4 playback with synthetic hands and real Blender windows."""
import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from airclay.config import config
from airclay.data_tools.demo import DemoRecorder, RecordingWindow, replay_video
from airclay.data_tools.synthetic import demo_frames
from airclay.interaction.runner import track
from airclay.learning import BACKENDS


def run(backend, checkpoint, output, repeats, *, boost_lock=None, boost_head=None):
    frames, _ = demo_frames()
    state = {"clock": None, "index": 0, "started": False}
    results = []
    window_show = RecordingWindow.show

    class FixtureCamera:
        def __init__(self, cfg, model):
            self.deadline = time.monotonic()

        def read(self):
            time.sleep(max(0., self.deadline - time.monotonic()))
            self.deadline = time.monotonic() + 1 / 30
            i = state["index"]
            if state["clock"] and time.monotonic() >= state["clock"]:
                state["index"] += 1
            frame = {**frames[min(i, len(frames)-1)], "timestamp_ms": time.monotonic() * 1000, "inference_ms": 0.}
            image = np.full((480, 640, 3), (41, 35, 26), np.uint8)
            cv2.putText(image, "Synthetic hand rehearsal", (15, 460), cv2.FONT_HERSHEY_SIMPLEX,
                        .65, (175, 190, 195), 1, cv2.LINE_AA)
            return frame, image

        def close(self):
            pass

    class Rehearsal(DemoRecorder):
        def __init__(self, cfg, backend, checkpoint):
            super().__init__(cfg, backend, checkpoint, root=output)

        def finish(self):
            video = super().finish()
            if video:
                results.append(video)
            return video

    def show(window, image, take):
        key = window_show(window, image, take)
        if results:
            return ord("q")
        if not state["started"]:
            state["started"] = True
            window.click(cv2.EVENT_LBUTTONUP, 15, image.shape[0] + 10, 0, None)
        if take:
            state["clock"] = take.clock
            if state["index"] >= len(frames):
                return ord("r")
        elif window.notice:
            raise RuntimeError(window.notice)
        return key

    with tempfile.TemporaryDirectory() as tmp:
        args = SimpleNamespace(backend=backend, checkpoint=checkpoint, boost_lock=boost_lock,
                               boost_head=boost_head, seconds=60,
                               no_preview=False, output=Path(tmp) / "latency.json")
        with patch("airclay.tracking.camera.Camera", FixtureCamera), patch.object(RecordingWindow, "show", show), \
                patch("airclay.data_tools.demo.DemoRecorder", Rehearsal):
            track(args, {**config(), "mirror": True, "orbit_direction": "surface"})
    assert len(results) == 1, "Did not publish a rehearsal"
    video = results[0]
    for i in range(repeats):
        result = replay_video(video, keep_final=False)
        print(json.dumps({"backend": backend, "replay": i+1, "mesh": result["mesh_sha256"],
                          "commits": len(result["commits"]), "skew_ms": result["max_commit_skew_ms"]}), flush=True)
        if backend == "rules":
            assert len(result["commits"]) == 4
        if result["commits"]:
            assert result["max_commit_skew_ms"] <= 100
    return video


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=BACKENDS, default="rules")
    parser.add_argument("--checkpoint")
    parser.add_argument("--boost-lock")
    parser.add_argument("--boost-head")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/demos")
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    run(args.backend, args.checkpoint, args.output, args.repeats, boost_lock=args.boost_lock, boost_head=args.boost_head)
