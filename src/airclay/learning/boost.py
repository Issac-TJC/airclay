"""Streaming equivalent of the AirClay experiment 2 boost scorer and onset decoder."""
from collections import deque
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from airclay.config import ROOT
from . import BOOST_METHODS


def file_digest(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


class BoostGate(nn.Module):
    """Same seven inputs and parameter names as the learned and ranked experiment heads."""

    def __init__(self):
        super().__init__()
        self.coefficient = nn.Sequential(nn.Linear(7, 8), nn.ReLU(), nn.Linear(8, 1))

    def forward(self, features):
        return self.coefficient(features).squeeze(-1).sigmoid()


class BoostDecoder:
    def __init__(self, window, threshold, coefficient, head=None):
        self.history = deque(maxlen=window)
        self.threshold = np.float32(threshold)
        self.coefficient = np.float32(coefficient)
        self.head = head
        self.reset()

    def reset(self):
        self.history.clear()
        self.previous_idle = False
        self.accepted = None

    @classmethod
    def load(cls, backend, checkpoint, seed, lock_path=None, head_path=None):
        method = BOOST_METHODS[backend]
        lock_path = Path(lock_path) if lock_path else (
            ROOT / "notebooks/runed/exp2_gru_boost" / f"gru_s{seed}" / "lock.json")
        if not lock_path.is_file():
            raise ValueError(f"Missing boost calibration: {lock_path}. Supply its --boost-lock.")
        lock = json.loads(lock_path.read_text())
        try:
            window = lock["window"]
            threshold = float(lock["validation_picks"][method]["1.0"]["threshold"])
            coefficient = float(lock["weak_fixed_coefficient"])
            digest = lock["checkpoint_sha256"]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Incomplete boost calibration for {method}: {lock_path}") from exc
        if (type(window) is not int or window < 1 or not np.isfinite(threshold) or
                threshold < 0 or not 0 <= coefficient <= 1):
            raise ValueError(f"Invalid boost calibration in {lock_path}")
        if file_digest(checkpoint) != digest:
            raise ValueError(f"GRU checkpoint does not match the calibration in {lock_path}")

        head = None
        if method != "weak_fixed_boost":
            filename = "learned_head.pt" if method == "learned_boost" else "ranked_head.pt"
            path = Path(head_path) if head_path else lock_path.with_name(filename)
            if not path.is_file():
                raise ValueError(f"{backend} needs a trained AirClay head. Supply --boost-head or place {filename} beside {lock_path}.")
            artifact = torch.load(path, map_location="cpu", weights_only=True)
            if (not isinstance(artifact, dict) or artifact.get("method") != method or
                    artifact.get("lock_sha256") != file_digest(lock_path) or "state_dict" not in artifact):
                raise ValueError(f"Boost head does not match {method} and {lock_path}")
            head = BoostGate().eval()
            head.load_state_dict(artifact["state_dict"])
            if not all(p.isfinite().all().item() for p in head.parameters()):
                raise ValueError(f"Non-finite weights in {path}")
        return cls(window, threshold, coefficient, head)

    def step(self, probabilities):
        """Return an onset pulse, keeping the last accepted label through low scores."""
        label = int(probabilities.argmax())
        active = probabilities[1:]
        active = active / max(active.sum(), 1e-12)
        ordered = np.sort(active)
        margin = np.float32(ordered[-1] - ordered[-2])
        self.history.append((label, margin))
        if label == 0:
            if self.previous_idle:
                self.accepted = None
            self.previous_idle = True
            return False
        self.previous_idle = False
        score = margin
        if len(self.history) == self.history.maxlen and all(c == label for c, _ in self.history):
            margins = np.array([m for _, m in self.history], dtype=np.float32)
            minimum = margins.min()
            bonus = max(np.float32(0), minimum + np.float32(.6) * (np.float32(1) - minimum) - margin)
            if bonus:
                alpha = self.coefficient
                if self.head is not None:
                    entropy = -np.sum(active * np.log(active.clip(min=1e-8))) / np.log(len(active))
                    features = np.array([margin, minimum, margins.mean(), margin - margins[0],
                                         ordered[-1], 1 - probabilities[0], entropy], dtype=np.float32)
                    with torch.inference_mode():
                        alpha = np.float32(self.head(torch.from_numpy(features)).item())
                score = margin + alpha * bonus
        # The experiment compares a float32 array to the calibration threshold.
        if score < self.threshold or self.accepted == label:
            return False
        self.accepted = label
        return True
