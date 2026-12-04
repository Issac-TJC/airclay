import json
import time
from pathlib import Path
from airclay.config import ROOT
from .state import Controller
from .protocol import Sender
from airclay.learning import BOOST_METHODS
from airclay.learning.features import LABELS, Resampler


class Pipeline:
    def __init__(self, cfg, backend="rules", checkpoint=None, *, boost_lock=None, boost_head=None):
        self.cfg, self.backend = cfg, backend
        self.preview_only = cfg.get("interaction_version", 1) == 2
        if self.preview_only and backend != "rules":
            raise ValueError("v2 hover preview does not run intent models; use --backend rules")
        if boost_lock and backend not in BOOST_METHODS:
            raise ValueError("--boost-lock requires a GRU boost backend")
        if boost_head and BOOST_METHODS.get(backend) not in ("learned_boost", "ranked_boost"):
            raise ValueError("--boost-head requires gru-learned-boost or gru-ranked-boost")
        self.predictor = self.boost = None
        if backend != "rules":
            from airclay.learning.inference import Predictor
            self.predictor = Predictor(checkpoint, "gru" if backend in BOOST_METHODS else backend)
        if backend in BOOST_METHODS:
            from airclay.learning.boost import BoostDecoder
            self.boost = BoostDecoder.load(backend, checkpoint, self.predictor.cfg.get("seed"), boost_lock, boost_head)
        self.reset()

    def reset(self):
        self.controller = Controller(self.cfg)
        if self.predictor:
            self.predictor.reset()
        if self.boost:
            self.boost.reset()
        self.resampler = Resampler(self.predictor.cfg["fps"] if self.predictor else self.cfg["fps"])

    def step(self, frame):
        result = []
        for sample in self.resampler.push(frame):
            if self.preview_only:
                result.append((sample, {"mode": "idle", "operation_id": 0, "paused": False, "outcome": None}))
                continue
            onset = None
            if self.boost:
                if sample.get("take_id") != self.predictor.previous_take_id:
                    self.boost.reset()
                probabilities = self.predictor.probabilities(sample)
                intent = LABELS[probabilities.argmax()]
                onset = self.boost.step(probabilities)
            else:
                intent = self.predictor.step(sample) if self.predictor else None
            result.append((sample, self.controller.step(sample, intent, onset=onset)))
        return result


def track(args, cfg):
    from airclay.tracking.camera import Camera, preview, render_preview
    from airclay.data_tools.demo import DemoRecorder, RecordingWindow, replay_command
    import cv2
    pipeline = Pipeline(cfg, args.backend, args.checkpoint, boost_lock=getattr(args, "boost_lock", None),
                        boost_head=getattr(args, "boost_head", None))
    sender = Sender(cfg)
    camera = window = take = None
    recording = False
    log = []
    start = time.monotonic()

    def resume_live():
        nonlocal sender, recording
        sender.close()
        sender = Sender(cfg)
        pipeline.reset()
        recording = False

    def abort_take(error):
        nonlocal take
        print(f"Demo recording failed: {error}\nRecovery folder: {take.folder}", flush=True)
        take.close()
        take = None
        window.notice = "Recording stopped (see terminal)"
        resume_live()

    def finish_take():
        nonlocal take
        finishing, take = take, None
        try:
            video = finishing.finish()
            if video:
                window.notice = f"Saved: runs/demos/{video.parent.name}"
                print(f"Saved demo: {video}\nReplay: {replay_command(video)}", flush=True)
            else:
                window.notice = "Recording cancelled"
        finally:
            if recording:
                resume_live()

    try:
        camera = Camera(cfg, ROOT / cfg["model_path"])
        if not args.no_preview and not pipeline.preview_only:
            window = RecordingWindow()
        while not args.seconds or time.monotonic() - start < args.seconds:
            frame, image = camera.read()
            active_sender = sender
            if take:
                try:
                    ready = take.poll()
                except (ValueError, RuntimeError, OSError) as exc:
                    abort_take(exc)
                    continue
                if ready and not recording:
                    pipeline.reset()
                    recording = True
                active_sender = take.sender if recording else None
            dominant = active_sender.controls() if active_sender else None
            if dominant and dominant != cfg["dominant"]:
                cfg["dominant"] = dominant
                pipeline.reset()
                # A new session rolls back an in-flight operation in Blender.
                active_sender.close()
                if recording:
                    active_sender = take.sender = Sender({**cfg, "port": take.blender.ready["port"]})
                else:
                    active_sender = sender = Sender(cfg)
            frame["dominant"] = cfg["dominant"]
            before = time.perf_counter()
            states = pipeline.step(frame)
            if active_sender:
                for sample, state in states:
                    active_sender.send(sample, state)
            mode = cfg.get("preview_profile", "hover2d") if pipeline.preview_only else pipeline.controller.mode
            log.append({"timestamp_ms": frame["timestamp_ms"], "inference_ms": frame["inference_ms"],
                        "classifier_ms": (time.perf_counter()-before)*1000,
                        "hands": len(frame["hands"]), "mode": mode})
            if args.no_preview:
                continue
            if window:
                image = render_preview(image, frame, mode, mirror=cfg["mirror"])
                if recording:
                    try:
                        take.write(image, time.monotonic())
                    except (cv2.error, OSError, RuntimeError) as exc:
                        abort_take(exc)
                key = window.show(image, take)
                if key in (ord("r"), ord("R")):
                    try:
                        if take:
                            finish_take()
                        elif mode != "idle":
                            window.notice = "Release the gesture, then press R"
                        else:
                            settings = {**cfg, "orbit_direction": sender.orbit_direction}
                            take = DemoRecorder(settings, args.backend, args.checkpoint)
                    except (OSError, RuntimeError, ValueError) as exc:
                        window.notice = "Demo error (see terminal)"
                        print(str(exc), flush=True)
            else:
                key = preview(image, frame, mode, mirror=cfg["mirror"])
            if key in (ord("q"), ord("Q"), 27):
                break
        if take:
            finish_take()
    finally:
        if take:
            take.close()
        # Closing the sender causes the receiver's timeout rollback.
        if camera:
            camera.close()
        sender.close()
        cv2.destroyAllWindows()
        output = Path(args.output or ROOT / ("runs/m1_track_latency.json" if pipeline.preview_only else "runs/track_latency.json"))
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(log, indent=2))
        print(f"Tracker stopped; {len(log)} frames, timing log: {output}")
