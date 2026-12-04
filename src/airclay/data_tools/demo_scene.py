"""Portable, time-stamped Blender scene changes for an AirClay demo take."""
import hashlib
import json
import sqlite3

import numpy as np


def mesh_digest(vertices):
    return hashlib.sha256(np.asarray(vertices, dtype="<f4").tobytes()).hexdigest()


class SceneWriter:
    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE samples(t REAL, state TEXT, indices BLOB, positions BLOB)")
        self.previous = None
        self.state = None

    def append(self, elapsed, vertices, state):
        vertices = np.asarray(vertices, dtype="<f4")
        if self.previous is None:
            changed = np.arange(len(vertices), dtype="<i4")
        else:
            if vertices.shape != self.previous.shape:
                raise ValueError("The demo clay topology changed while recording")
            changed = np.flatnonzero(np.any(vertices != self.previous, axis=1)).astype("<i4")
        if len(changed) or state != self.state:
            self.db.execute("INSERT INTO samples VALUES (?, ?, ?, ?)",
                            (elapsed, json.dumps(state, allow_nan=False), changed.tobytes(),
                             vertices[changed].tobytes()))
            self.previous = vertices.copy()
            self.state = state

    def close(self):
        self.db.commit()
        self.db.close()


class SceneReader:
    def __init__(self, path):
        self.db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        try:
            self.rows = iter(self.db.execute("SELECT * FROM samples ORDER BY rowid"))
            self.pending = next(self.rows, None)
            if self.pending is None or self.pending[0] != 0:
                raise ValueError("Missing initial clay state in scene.sqlite")
        except BaseException:
            self.db.close()
            raise

    def due(self, elapsed):
        while self.pending is not None and self.pending[0] <= elapsed:
            t, state, indices, positions = self.pending
            yield (t, json.loads(state), np.frombuffer(indices, dtype="<i4"),
                   np.frombuffer(positions, dtype="<f4").reshape(-1, 3))
            self.pending = next(self.rows, None)

    def close(self):
        self.db.close()
