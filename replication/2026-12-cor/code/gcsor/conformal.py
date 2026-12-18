"""Calibrate simultaneous residual scores and construct prediction intervals."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np


def uncertainty_scale(X: np.ndarray, adjacencies: np.ndarray | None = None) -> np.ndarray:
    """Compute a positive heteroskedastic scale from observable pre-decision stress variables."""
    vol = X[:, :, 6]
    cancel = X[:, :, 4]
    latency = X[:, :, 8]
    disloc = np.abs(X[:, :, 9])
    raw = 0.10 + 0.15*vol + 0.10*cancel + 0.045*latency + 0.08*disloc
    if adjacencies is not None:
        smoothed = np.empty_like(raw)
        for t, A in enumerate(adjacencies):
            smoothed[t] = 0.75*raw[t] + 0.25*(A @ raw[t])
        raw = smoothed
    return np.maximum(raw, 1e-6)

@dataclass
class SimultaneousConformal:
    alpha: float = 0.10
    qhat_: float | None = None

    def fit(self, y: np.ndarray, pred: np.ndarray, scale: np.ndarray) -> "SimultaneousConformal":
        score = np.max(np.abs(y-pred) / np.maximum(scale, 1e-12), axis=1)
        n = len(score)
        if not (0.0 < self.alpha < 1.0):
            raise ValueError("alpha must lie in (0, 1)")
        k = int(np.ceil((n + 1) * (1 - self.alpha)))
        # Exact split-conformal convention: if the requested rank is n+1,
        # use an infinite threshold rather than truncating to the sample maximum.
        self.qhat_ = float(np.inf if k == n + 1 else np.sort(score)[k - 1])
        return self

    def half_width(self, scale: np.ndarray) -> np.ndarray:
        if self.qhat_ is None:
            raise RuntimeError("fit must be called before half_width")
        return self.qhat_ * scale

    @staticmethod
    def coverage(y: np.ndarray, pred: np.ndarray, half_width: np.ndarray) -> tuple[float, np.ndarray]:
        hits = np.abs(y-pred) <= half_width
        return float(np.mean(np.all(hits, axis=1))), hits.mean(axis=0)
