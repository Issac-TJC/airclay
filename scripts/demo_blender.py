"""Blender half of a demo take. The existing live receiver owns gesture handling."""
import json
import time
import traceback
from pathlib import Path

import bpy
from mathutils import Quaternion, Vector

import airclay_blender as addon
from airclay.data_tools.demo_scene import SceneReader, SceneWriter, mesh_digest


def reply(control, name, value):
    path = control / name
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, allow_nan=False))
    tmp.replace(path)


def scene_state(rv, settings, mode, pointer, operation, outcome):
    return dict(rotation=list(rv.view_rotation), location=list(rv.view_location), distance=rv.view_distance,
                projection=rv.view_perspective, radius=settings.radius, dominant=settings.dominant,
                orbit_direction=settings.orbit_direction, mode=mode, pointer=list(pointer),
                operation=operation, outcome=outcome)


class DemoScene:
    def __init__(self, control, request, area, obj):
        self.control = control
        self.folder = Path(request["folder"])
        self.recording = request["mode"] == "record"
        self.area = area
        self.rv = area.spaces.active.region_3d
        self.settings = bpy.context.scene.airclay
        self.obj = obj
        self.clock = None
        self.speed = 1.
        self.commits = []
        self.last_commit = None
        self.vertices = addon.mesh_array(obj)
        self.last_state = None
        self.overlay = None
        if self.recording:
            self.io = SceneWriter(self.folder / "scene.sqlite")
            self.read_scene(0.)
            port = addon._runtime.sock.getsockname()[1]
        else:
            self.io = SceneReader(self.folder / "scene.sqlite")
            self.duration = request["settings"]["duration"]
            self.apply_due(0.)
            self.overlay = bpy.types.SpaceView3D.draw_handler_add(self.draw, (), "WINDOW", "POST_PIXEL")
            port = None
        reply(control, "ready.json", {"port": port})

    def read_scene(self, elapsed):
        runtime = addon._runtime
        if runtime is None or runtime.obj != self.obj or not self.settings.running:
            raise RuntimeError("The rehearsal clay receiver was stopped or its target changed")
        packet = runtime.packet or {}
        state = scene_state(self.rv, self.settings, runtime.mode, runtime.pointer,
                            packet.get("operation_id"), packet.get("outcome"))
        state["session"] = packet.get("session")
        state["lens"] = self.area.spaces.active.lens
        point, radius = addon.brush_circle(runtime)
        w, h = runtime.region.width, runtime.region.height
        state["brush"] = [point[0] / w, point[1] / h, radius / h]
        self.io.append(elapsed, addon.mesh_array(self.obj), state)
        self.last_state = state

    def draw(self):
        if bpy.context.area == self.area and self.last_state:
            w, h = bpy.context.region.width, bpy.context.region.height
            if "brush" in self.last_state:
                x, y, radius = self.last_state["brush"]
            else:
                x, top = self.last_state["pointer"]
                y, radius = 1 - top, 10 / h
            addon.draw_brush((x * w, y * h), radius * h, self.last_state["mode"], self.settings.status)

    def apply_due(self, elapsed):
        mesh_changed = False
        state = None
        commits = []
        for t, state, indices, positions in self.io.due(elapsed):
            if len(indices):
                self.vertices[indices] = positions
                mesh_changed = True
            key = (state.get("session"), state["operation"])
            if state["outcome"] == "commit" and key != self.last_commit:
                self.last_commit = key
                commits.append(t)
        if mesh_changed:
            addon.set_mesh(self.obj, self.vertices)
        if state is not None:
            if "lens" in state:
                self.area.spaces.active.lens = state["lens"]
            self.rv.view_perspective = state["projection"]
            addon.restore_view(self.rv, (Quaternion(state["rotation"]), Vector(state["location"]), state["distance"]))
            self.settings.radius = state["radius"]
            self.settings.dominant = state["dominant"]
            self.settings.orbit_direction = state["orbit_direction"]
            self.settings.status = f"Replay | {state['mode']} | radius {state['radius']:.2f}"
            self.last_state = state
            self.area.tag_redraw()
            applied = time.monotonic() - self.clock if self.clock else 0.
            self.commits.extend([t, applied] for t in commits)

    def finish(self, elapsed):
        self.io.close()
        if self.overlay is not None:
            bpy.types.SpaceView3D.draw_handler_remove(self.overlay, "WINDOW")
            self.area.tag_redraw()
        state = self.last_state
        actual = scene_state(self.rv, self.settings, state["mode"], state["pointer"],
                             state["operation"], state["outcome"])
        reply(self.control, "done.json", dict(end=elapsed, mesh_sha256=mesh_digest(addon.mesh_array(self.obj)),
                                              final=actual, commits=self.commits))

    def tick(self):
        try:
            if self.clock is None:
                path = self.control / "start.json"
                if not path.is_file():
                    return .02
                start = json.loads(path.read_text())
                self.clock, self.speed = start["clock"], start["speed"]
            elapsed = (time.monotonic() - self.clock) * self.speed
            if elapsed < 0:
                return .01
            stopped = (self.control / "stop").exists()
            if self.recording:
                if stopped:
                    addon._runtime.tick()  # Apply any release packet already in the socket.
                self.read_scene(elapsed)
            else:
                self.apply_due(elapsed)
            if stopped or (not self.recording and elapsed >= self.duration):
                self.finish(elapsed)
                return None
            return 1 / 120
        except Exception:
            reply(self.control, "error.json", traceback.format_exc())
            return None
