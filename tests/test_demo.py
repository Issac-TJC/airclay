import sys

import numpy as np
import pytest

from airclay import cli
from airclay.config import config
from airclay.data_tools import demo
from airclay.data_tools.demo_scene import SceneReader, SceneWriter


def test_scene_records_sparse_motion_and_timeout_rollback(tmp_path):
    path = tmp_path / "scene.sqlite"
    original = np.zeros((3, 3), dtype=np.float32)
    moved = original.copy()
    moved[1] = (1, 2, 3)
    writer = SceneWriter(path)
    writer.append(0., original, {"mode": "idle"})
    writer.append(.03, original, {"mode": "idle"})
    writer.append(.2, moved, {"mode": "sculpt"})
    writer.append(.8, original, {"mode": "idle", "outcome": "cancel"})
    writer.close()

    reader = SceneReader(path)
    vertices = np.empty_like(original)
    for t, state, indices, positions in reader.due(.5):
        if t > 0:
            assert indices.tolist() == [1]
        vertices[indices] = positions
    np.testing.assert_array_equal(vertices, moved)
    assert not list(reader.due(.79))
    pending = list(reader.due(.8))
    assert len(pending) == 1
    t, state, indices, positions = pending[0]
    assert state["outcome"] == "cancel"
    vertices[indices] = positions
    np.testing.assert_array_equal(vertices, original)
    assert reader.pending is None
    reader.close()


@pytest.mark.parametrize("name", ["camera.mp4", "demo.json", "scene.sqlite"])
def test_missing_companion_is_reported_before_opening_blender(tmp_path, name, monkeypatch):
    for filename in {"camera.mp4", "demo.json", "scene.sqlite"} - {name}:
        (tmp_path / filename).touch()
    monkeypatch.setattr(demo, "DemoBlender", lambda *args: pytest.fail("launched Blender"))
    with pytest.raises(ValueError, match=name):
        demo.replay_video(tmp_path / "camera.mp4")


def test_cancel_during_warmup_preserves_other_takes(tmp_path, monkeypatch):
    class FakeBlender:
        def __init__(self, *args):
            self.closed = False

        def close(self):
            self.closed = True

    monkeypatch.setattr(demo, "DemoBlender", FakeBlender)
    first = demo.DemoRecorder(config(), "rules", root=tmp_path)
    second = demo.DemoRecorder(config(), "mlp", root=tmp_path)
    assert first.folder != second.folder
    assert first.finish() is None and first.blender.closed
    assert not first.folder.exists() and second.folder.is_dir()
    second.finish()


def test_mp4_cli_routes_to_synchronized_replay(monkeypatch):
    calls = []
    monkeypatch.setattr(demo, "replay_video", lambda video, **kw: calls.append((video, kw)))
    monkeypatch.setattr(sys, "argv", ["airclay", "replay", "take/camera.mp4"])
    cli.main()
    assert calls == [("take/camera.mp4", {"speed": 1., "show": True})]
