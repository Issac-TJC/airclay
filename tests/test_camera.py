"""Check raw capture, interactive display and Blender pointer orientation."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from airclay.config import config
from airclay.data_tools.synthetic import hand
from airclay.interaction.protocol import build_packet, image_to_region
from airclay.interaction.runner import Pipeline
from airclay.tracking.camera import Camera, HandMatcher, preview


@pytest.mark.parametrize("orientation", [False, True, None])
@pytest.mark.parametrize("mirror", [False, True])
def test_rightward_sculpt_respects_display_orientation(orientation, mirror):
    cfg = {**config(), "mirror": mirror}
    pipeline = Pipeline(cfg)
    # A rightward drag moves left in a front camera's raw image. Older
    # recordings without the orientation flag already use selfie coordinates.
    positions = (.46, .40) if orientation is False else (.54, .60)
    pointers = []
    for i in range(14):
        x = positions[1] if i == 13 else positions[0]
        frame = {"timestamp_ms": i * 1000 / 30, "hands": {
            "Left": hand(.3, .5, side="Left"), "Right": hand(x, .4, closed=i > 0)}}
        if orientation is not None:
            frame["mirrored"] = orientation
        sample, state = pipeline.step(frame)[0]
        packet = build_packet(sample, state, cfg, "drag", i)
        if state["mode"] == "sculpt":
            pointers.append(image_to_region(packet["hands"]["Right"]["pointer"], 800, 600))
    start, end = (.54, .60) if mirror else positions
    assert pointers[0] == pytest.approx((start * 800, 360))
    assert pointers[-1] == pytest.approx((end * 800, 360))


@pytest.mark.parametrize("side", ["Left", "Right"])
def test_camera_keeps_raw_pixels_landmarks_and_handedness(side, monkeypatch):
    observed = hand(.25, .5, side=side)
    model_result = SimpleNamespace(
        hand_landmarks=[[SimpleNamespace(x=x, y=y, z=z) for x, y, z in observed["image"]]],
        hand_world_landmarks=[[SimpleNamespace(x=x, y=y, z=z) for x, y, z in observed["world"]]],
        handedness=[[SimpleNamespace(category_name=side, score=.98)]],
    )
    # Asymmetric image makes an accidental horizontal flip observable.
    raw = np.zeros((240, 320, 3), dtype=np.uint8)
    raw[:, :160] = (30, 60, 90)
    raw[:, 160:] = (90, 60, 30)
    seen = []

    def detect(image, timestamp):
        seen.append(image.copy())
        return model_result

    camera = Camera.__new__(Camera)
    camera.cv2, camera.cfg = cv2, config()
    camera.mp = SimpleNamespace(Image=lambda **kwargs: kwargs["data"],
                                ImageFormat=SimpleNamespace(SRGB=1))
    camera.cap = SimpleNamespace(read=lambda: (True, raw.copy()))
    camera.detector = SimpleNamespace(detect_for_video=detect)
    camera.matcher, camera.last_t = HandMatcher(smoothing=1), -1
    frame, image = camera.read()

    np.testing.assert_array_equal(seen[0], cv2.cvtColor(raw, cv2.COLOR_BGR2RGB))
    np.testing.assert_array_equal(image, raw)
    assert frame["mirrored"] is False
    assert set(frame["hands"]) == {side}
    assert frame["hands"][side]["side"] == side
    np.testing.assert_array_equal(frame["hands"][side]["image"], observed["image"])
    np.testing.assert_array_equal(frame["hands"][side]["world"], observed["world"])

    shown, texts = [], []
    put_text = cv2.putText

    def capture_text(image, text, position, *args):
        texts.append((text, position))
        return put_text(image, text, position, *args)

    monkeypatch.setattr(cv2, "putText", capture_text)
    monkeypatch.setattr(cv2, "imshow", lambda title, image: shown.append(image.copy()))
    monkeypatch.setattr(cv2, "waitKey", lambda delay: ord("q"))
    assert preview(image.copy(), frame, "raw preview") == ord("q")
    np.testing.assert_array_equal(shown[0][-1], raw[-1])
    wrist = observed["image"][0]
    assert (side, (int(wrist[0] * 320), int(wrist[1] * 240))) in texts

    texts.clear()
    preview(image, frame, "sculpt", mirror=True)
    np.testing.assert_array_equal(shown[-1][-1], raw[-1, ::-1])
    assert (side, (int((1 - wrist[0]) * 320), int(wrist[1] * 240))) in texts
    np.testing.assert_array_equal(image, raw)
    np.testing.assert_array_equal(frame["hands"][side]["image"], observed["image"])
