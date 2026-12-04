import json
import runpy

import numpy as np
import pytest
import torch

from airclay.config import ROOT, config
from airclay.data_tools.synthetic import hand
from airclay.interaction.state import Controller
from airclay.learning.boost import BoostDecoder, BoostGate, file_digest


def test_streaming_decoder_matches_experiment_for_all_heads():
    reference = runpy.run_path(str(ROOT / "scripts/airclay_gru_boost.py"))
    rng = np.random.default_rng(42)
    probabilities = rng.dirichlet([.4, .5, .5, .5], 240)
    probabilities = np.vstack((np.repeat(probabilities, 4, axis=0), [[1., 0., 0., 0.]]))
    active = probabilities[:, 1:]
    active = active / active.sum(axis=1, keepdims=True).clip(min=1e-12)
    item = reference["prepare_scores"](np.arange(len(active)),
                                       np.column_stack((probabilities[:, 0], 1 - probabilities[:, 0])),
                                       active, probabilities.argmax(axis=1) != 0)
    offline = reference["boost"]
    inputs = offline["boost_inputs"](item, 3)
    torch.manual_seed(42)
    model = offline["BoostGate"]().eval()
    head = BoostGate().eval()
    head.load_state_dict(model.state_dict())
    scores, _ = offline["boost_scores"](model, inputs, .25)
    for method, gate in (("weak_fixed_boost", None), ("learned_boost", head)):
        for threshold in (.52, .83, .9998587462455377):
            decoder = BoostDecoder(3, threshold, .25, gate)
            emitted = [(i, int(p.argmax()) - 1) for i, p in enumerate(probabilities) if decoder.step(p)]
            assert emitted == reference["make_decoder"](item)(scores[method], threshold)
            decoder.reset()
            assert not decoder.history and decoder.accepted is None


def test_boost_starts_once_holds_and_commits_on_release():
    controller = Controller(config())
    hands = {"Right": hand(.6, .5), "Left": hand(.3, .5, side="Left")}

    def step(t, intent, onset, take="first"):
        return controller.step({"hands": hands, "timestamp_ms": t, "take_id": take}, intent, onset=onset)

    step(0, "idle", False)
    assert step(100, "sculpt", False)["mode"] == "idle"
    assert step(350, "sculpt", False)["mode"] == "idle"
    assert step(383, "sculpt", True)["mode"] == "sculpt"
    assert step(500, "sculpt", False)["operation_id"] == 1
    assert step(540, "idle", False)["mode"] == "sculpt"
    assert step(660, "idle", False)["outcome"] == "commit"
    step(690, "idle", False)
    assert step(730, "orbit", True)["operation_id"] == 2
    cut = step(770, "idle", False, take="second")
    assert (cut["mode"], cut["outcome"], cut["operation_id"]) == ("idle", "cancel", 2)


@pytest.mark.parametrize("method", ["learned", "ranked"])
def test_head_requires_matching_calibration_and_method(tmp_path, method):
    checkpoint = tmp_path / "base.pt"
    checkpoint.write_bytes(b"GRU fixture")
    lock = tmp_path / "lock.json"
    lock.write_text(json.dumps({
        "window": 3, "weak_fixed_coefficient": .25, "checkpoint_sha256": file_digest(checkpoint),
        "validation_picks": {f"{method}_boost": {"1.0": {"threshold": .8}}},
    }))
    backend = f"gru-{method}-boost"
    with pytest.raises(ValueError, match="needs a trained AirClay head"):
        BoostDecoder.load(backend, checkpoint, 42, lock)

    path = lock.with_name(f"{method}_head.pt")
    artifact = {"method": f"{method}_boost", "lock_sha256": file_digest(lock),
                "state_dict": BoostGate().state_dict()}
    torch.save(artifact, path)
    decoder = BoostDecoder.load(backend, checkpoint, 42, lock)
    for key, value in decoder.head.state_dict().items():
        torch.testing.assert_close(value, artifact["state_dict"][key])
    torch.save({**artifact, "method": "wrong"}, path)
    with pytest.raises(ValueError, match="head does not match"):
        BoostDecoder.load(backend, checkpoint, 42, lock)
    checkpoint.write_bytes(b"different GRU")
    with pytest.raises(ValueError, match="checkpoint does not match"):
        BoostDecoder.load(backend, checkpoint, 42, lock)
