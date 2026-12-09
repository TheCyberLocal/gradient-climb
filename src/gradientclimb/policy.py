"""Small, portable controllers for the original simulator."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .simulation import FEATURE_NAMES, SIMULATOR_VERSION


class LinearPolicy:
    def __init__(self, weights: np.ndarray):
        self.weights = np.asarray(weights, dtype=np.float32)
        if self.weights.shape != (len(FEATURE_NAMES) + 1, 4):
            raise ValueError("Expected one linear logit row per feature plus bias")

    def act(self, observations: np.ndarray) -> np.ndarray:
        frame = observations[:, -len(FEATURE_NAMES) :]
        logits = frame @ self.weights[:-1] + self.weights[-1]
        return logits.argmax(axis=1).astype(np.int64)

    def save(self, path: Path) -> str:
        payload = {
            "format": "gradientclimb-linear-1",
            "simulator_version": SIMULATOR_VERSION,
            "features": list(FEATURE_NAMES),
            "weights": self.weights.tolist(),
        }
        encoded = (json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n").encode()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(encoded)
        return hashlib.sha256(encoded).hexdigest()

    @classmethod
    def load(cls, path: Path) -> LinearPolicy:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if (
            payload.get("format") != "gradientclimb-linear-1"
            or payload.get("simulator_version") != SIMULATOR_VERSION
            or tuple(payload.get("features", ())) != FEATURE_NAMES
        ):
            raise ValueError("Model is incompatible with this simulator")
        return cls(np.asarray(payload["weights"], dtype=np.float32))


class RandomPolicy:
    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed)

    def act(self, observations: np.ndarray) -> np.ndarray:
        return self.rng.integers(0, 4, len(observations))


class AlwaysGasPolicy:
    def act(self, observations: np.ndarray) -> np.ndarray:
        return np.ones(len(observations), dtype=np.int64)


class SpeedGovernorPolicy:
    """Transparent speed-limiting baseline with no course-specific tuning."""

    def act(self, observations: np.ndarray) -> np.ndarray:
        frame = observations[:, -len(FEATURE_NAMES) :]
        speed = frame[:, 0] * 12
        forward_slope = frame[:, 16]
        brake = (speed > 10) | ((forward_slope < -0.65) & (speed > 6))
        return np.where(brake, 2, 1).astype(np.int64)
