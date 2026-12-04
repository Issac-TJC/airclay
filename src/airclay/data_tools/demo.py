"""A take contains annotated camera frames and the changes applied by Blender."""
import bisect
import json
import math
import os
import shlex
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2

from airclay.config import BLENDER, ROOT
from airclay.interaction.protocol import Sender
from .demo_scene import SceneReader


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, allow_nan=False))
    tmp.replace(path)


def blender_executable():
    override = os.environ.get("AIRCLAY_BLENDER")
    candidates = [override] if override else [BLENDER, "/Applications/Blender.app/Contents/MacOS/Blender", "blender"]
    for candidate in candidates:
        executable = shutil.which(str(candidate))
        if executable:
            return executable
    raise RuntimeError("Blender executable not found. Set AIRCLAY_BLENDER to its executable path.")


def demo_window_sizes():
    """Reserve the left side of the Mac presentation display for the camera."""
    if sys.platform == "darwin":
        import ctypes
        graphics = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
        display = graphics.CGMainDisplayID()
        width, height = graphics.CGDisplayPixelsWide(display), graphics.CGDisplayPixelsHigh(display)
        if width >= 800 and height >= 600:
            camera_width = min(640, width * 2 // 5)
            return camera_width, width - camera_width - 24, height - 110
    return None


def open_video_window(name):
    sizes = demo_window_sizes()
    if sizes:
        cv2.namedWindow(name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(name, sizes[0], min(sizes[2], int(sizes[0] * .81)))
        cv2.moveWindow(name, 6, 45)
    else:
        cv2.namedWindow(name, cv2.WINDOW_AUTOSIZE)


class DemoBlender:
    """Each take gets a factory-startup process and a private rendezvous directory."""
    def __init__(self, folder, mode, settings):
        executable = blender_executable()
        self.temp = tempfile.TemporaryDirectory(prefix="airclay-demo-")
        self.control = Path(self.temp.name)
        self.ready = None
        try:
            write_json(self.control / "request.json", dict(folder=str(folder.resolve()), mode=mode, settings=settings))
            window = []
            sizes = demo_window_sizes()
            if sizes:
                left, width, height = sizes
                window = ["--window-geometry", str(left + 16), "54", str(width), str(height)]
            with (self.control / "blender.log").open("w") as log:
                self.process = subprocess.Popen(
                    [executable, "--factory-startup", *window, "--python-exit-code", "1", "--python",
                     str(ROOT / "scripts/launch_blender.py"), "--", "--demo-control", str(self.control)],
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        except BaseException:
            self.temp.cleanup()
            raise
        self.deadline = time.monotonic() + 40

    def check(self):
        error = self.control / "error.json"
        if error.exists():
            raise RuntimeError("Demo Blender: " + json.loads(error.read_text()))
        if self.process.poll() is not None:
            tail = (self.control / "blender.log").read_text(errors="replace")[-900:]
            raise RuntimeError(f"Demo Blender closed unexpectedly. {tail}")

    def poll_ready(self):
        self.check()
        if self.ready is None:
            path = self.control / "ready.json"
            if path.exists():
                self.ready = json.loads(path.read_text())
            elif time.monotonic() > self.deadline:
                raise RuntimeError("Timed out waiting for the demo clay scene")
        return self.ready

    def start(self, clock, speed=1.):
        write_json(self.control / "start.json", dict(clock=clock, speed=speed))

    def result(self, timeout=8):
        path = self.control / "done.json"
        deadline = time.monotonic() + timeout
        while not path.exists():
            self.check()
            if time.monotonic() >= deadline:
                raise RuntimeError("Timed out finalizing the Blender demo")
            time.sleep(.01)
        return json.loads(path.read_text())

    def close(self, keep_window=False):
        if not keep_window and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=4)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.temp.cleanup()


class DemoRecorder:
    def __init__(self, cfg, backend, checkpoint=None, root=None):
        root = Path(root or ROOT / "runs/demos")
        root.mkdir(parents=True, exist_ok=True)
        prefix = time.strftime("%Y%m%d-%H%M%S-") + backend + "-"
        self.folder = Path(tempfile.mkdtemp(prefix=prefix, suffix=".partial", dir=root))
        self.cfg = dict(cfg)
        self.backend = backend
        self.checkpoint = Path(checkpoint).name if checkpoint else None
        self.clock = self.writer = self.sender = None
        self.frame_times = []
        try:
            self.blender = DemoBlender(self.folder, "record", self.cfg)
        except BaseException:
            self.folder.rmdir()  # This unique staging directory is still empty.
            raise

    def poll(self):
        ready = self.blender.poll_ready()
        if ready is not None and self.clock is None:
            self.sender = Sender({**self.cfg, "port": ready["port"]})
            self.clock = time.monotonic() + 3
            self.blender.start(self.clock)
        return self.clock is not None and time.monotonic() >= self.clock

    def write(self, image, shown):
        if self.writer is None:
            h, w = image.shape[:2]
            self.writer = cv2.VideoWriter(str(self.folder / "camera.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                          self.cfg["fps"], (w, h))
            if not self.writer.isOpened():
                raise RuntimeError("Cannot create demo camera.mp4")
        self.writer.write(image)
        self.frame_times.append(max(0., shown - self.clock))

    def label(self):
        if self.clock is None:
            return "Opening Blender..."
        seconds = self.clock - time.monotonic()
        return f"Ready in {math.ceil(seconds)}" if seconds > 0 else f"REC  {-seconds:.1f}s"

    def finish(self):
        if not self.frame_times:
            self.close()
            shutil.rmtree(self.folder)
            return None
        try:
            (self.blender.control / "stop").touch()
            self.writer.release()
            self.writer = None
            scene = self.blender.result()
            manifest = dict(format="airclay-demo-v1", backend=self.backend, checkpoint=self.checkpoint,
                            mirror=self.cfg["mirror"], video_times=self.frame_times, scene=scene,
                            duration=max(scene["end"], self.frame_times[-1]))
            write_json(self.folder / "demo.json", manifest)
            read_take(self.folder / "camera.mp4")
            published = self.folder.with_suffix("")
            self.folder.rename(published)
            return published / "camera.mp4"
        finally:
            self.close()

    def close(self):
        if self.writer is not None:
            self.writer.release()
        if self.sender is not None:
            self.sender.close()
        self.blender.close()


def replay_command(video):
    return shlex.join([str(ROOT / ".venv/bin/airclay"), "replay", str(video.resolve())])


def read_take(video):
    video = Path(video)
    if video.name != "camera.mp4":
        raise ValueError("Select the camera.mp4 inside an AirClay demo folder")
    folder = video.parent
    for name in ("camera.mp4", "demo.json", "scene.sqlite"):
        if not (folder / name).is_file():
            raise ValueError(f"Incomplete demo: missing {folder / name}")
    info = json.loads((folder / "demo.json").read_text())
    if not isinstance(info, dict) or info.get("format") != "airclay-demo-v1":
        raise ValueError("Unsupported AirClay demo format")
    times = info.get("video_times")
    duration = info.get("duration")
    scene = info.get("scene")
    if (not isinstance(times, list) or not times or
            not all(isinstance(t, (int, float)) and math.isfinite(t) and t >= 0 for t in times)
            or any(b < a for a, b in zip(times, times[1:]))
            or not isinstance(duration, (int, float)) or not math.isfinite(duration) or duration < times[-1]
            or not isinstance(info.get("backend"), str)
            or not isinstance(scene, dict) or not isinstance(scene.get("mesh_sha256"), str)
            or not isinstance(scene.get("final"), dict)
            or not {"rotation", "location", "distance", "radius"} <= scene["final"].keys()):
        raise ValueError("Invalid demo timeline or final clay state")
    try:
        SceneReader(folder / "scene.sqlite").close()
    except sqlite3.Error as exc:
        raise ValueError(f"Cannot read scene.sqlite: {exc}") from exc
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened() or round(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != len(times) or not cap.read()[0]:
            raise ValueError("camera.mp4 is unreadable or its frame count differs from demo.json")
    finally:
        cap.release()
    return info


class RecordingWindow:
    name = "AirClay camera (Q to stop)"
    button_width = 140
    footer_height = 38

    def __init__(self):
        self.clicked = False
        self.image_height = 0
        self.notice = ""
        open_video_window(self.name)
        cv2.setMouseCallback(self.name, self.click)

    def click(self, event, x, y, flags, param):
        if (event == cv2.EVENT_LBUTTONUP and 0 <= x < self.button_width
                and self.image_height <= y < self.image_height + self.footer_height):
            self.clicked = True

    def show(self, image, take):
        self.image_height = image.shape[0]
        window = cv2.copyMakeBorder(image, 0, self.footer_height, 0, 0, cv2.BORDER_CONSTANT, value=(31, 31, 31))
        y = self.image_height
        cv2.rectangle(window, (0, y), (self.button_width - 1, y + self.footer_height), (48, 52, 142), -1)
        cv2.putText(window, "Stop [R]" if take else "Record [R]", (10, y + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(window, take.label() if take else self.notice, (150, y + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, .50, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(self.name, window)
        key = cv2.waitKey(1) & 255
        if cv2.getWindowProperty(self.name, cv2.WND_PROP_VISIBLE) < 1:
            return 27
        if self.clicked:
            self.clicked = False
            return ord("r")
        return key


def replay_video(video, *, speed=1., show=True, keep_final=True):
    import numpy as np
    video = Path(video)
    info = read_take(video)
    if not math.isfinite(speed) or speed <= 0:
        raise ValueError("Replay speed must be positive")
    cap = cv2.VideoCapture(str(video))
    blender = None
    keep_window = False
    title = "AirClay | Replay (Q to stop)"
    shown = []
    def present(image, label):
        if show:
            h = image.shape[0]
            cv2.rectangle(image, (0, h - 30), (image.shape[1], h), (30, 30, 30), -1)
            cv2.putText(image, label, (10, h - 8), cv2.FONT_HERSHEY_SIMPLEX, .55,
                        (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow(title, image)

    def quit_requested():
        if not show:
            time.sleep(.002)
            return False
        return ((cv2.waitKey(1) & 255) in (ord("q"), ord("Q"), 27)
                or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1)

    try:
        ok, first = cap.read()
        if not ok:
            raise ValueError(f"Cannot decode {video}")
        if show:
            open_video_window(title)
        present(first.copy(), "Replay | Opening Blender...")
        blender = DemoBlender(video.parent, "replay", {"duration": info["duration"]})
        while not blender.poll_ready():
            if quit_requested():
                return
            time.sleep(.008)
        clock = time.monotonic() + .30
        blender.start(clock, speed)
        times = info["video_times"]
        index = 0
        cancelled = False
        while True:
            elapsed = (time.monotonic() - clock) * speed
            due = bisect.bisect_right(times, elapsed)
            presented_index = None
            if index < due:
                # Drop late display frames, keeping scene changes on the original clock.
                while index < due - 1:
                    if index and not cap.grab():
                        raise ValueError("Unexpected end of camera.mp4")
                    index += 1
                if index == 0:
                    image = first
                else:
                    ok, image = cap.read()
                    if not ok:
                        raise ValueError("Unexpected end of camera.mp4")
                present(image, f"Replay | {info['backend']} | {times[index]:.1f}s")
                presented_index = index
                index += 1
            quit_now = quit_requested()
            if presented_index is not None:
                shown.append((presented_index, time.monotonic() - clock))
            if quit_now:
                (blender.control / "stop").touch()
                cancelled = True
                break
            if index == len(times) and elapsed >= info["duration"]:
                break
            blender.check()
        result = blender.result()
        if not cancelled:
            expected = info["scene"]
            if result["mesh_sha256"] != expected["mesh_sha256"]:
                raise ValueError("Replay ended with a different clay mesh")
            for key in ("rotation", "location", "distance", "radius"):
                if not np.allclose(result["final"][key], expected["final"][key], atol=1e-5):
                    raise ValueError(f"Replay ended with different {key}")
            # Compare both presentation clocks at each commit, preserving the original
            # offset between a camera frame and its corresponding Blender change.
            shown_indices = [i for i, _ in shown]
            errors = []
            for source, applied in result["commits"]:
                frame_index = max(0, bisect.bisect_right(times, source) - 1)
                pos = min(len(shown) - 1, bisect.bisect_left(shown_indices, frame_index))
                _, displayed = shown[pos]
                errors.append(1000 * abs((applied - source / speed) - (displayed - times[frame_index] / speed)))
            result["max_commit_skew_ms"] = max(errors, default=None)
            print("Replay complete. Final clay, view and brush verified.", flush=True)
            if errors and show:
                print(f"{len(errors)} gesture commits; maximum replay clock skew: {max(errors):.1f} ms", flush=True)
        keep_window = keep_final
        return result
    finally:
        cap.release()
        if show:
            cv2.destroyAllWindows()
        if blender:
            blender.close(keep_window=keep_window)
