"""Construct venue-dependence matrices for the structured routing penalty."""

from __future__ import annotations
import numpy as np

# Column positions corresponding to entries in data.FEATURE_NAMES
_GRAPH_COLS = (0, 1, 3, 8, 9)  # spread, depth, order flow, latency, dislocation
_GRAPH_SCALES = np.array([0.45, 0.55, 1.25, 0.50, 0.35])


def adjacency_from_features(x: np.ndarray) -> np.ndarray:
    """Construct a symmetric venue adjacency matrix from pre-decision features.

    Similar venues receive larger edges. The scale constants are fixed ex ante and do
    not use future samples, avoiding a subtle form of full-sample normalization leakage.
    """
    x = np.asarray(x, dtype=float)
    z = x[:, _GRAPH_COLS].copy()
    z[:, 1] = np.log(np.maximum(z[:, 1], 1e-6))
    z = z / _GRAPH_SCALES
    diff = z[:, None, :] - z[None, :, :]
    d = np.sqrt(np.mean(diff*diff, axis=2))
    A = np.exp(-d)
    np.fill_diagonal(A, 0.0)
    return 0.5*(A + A.T)


def normalize_adjacency(A: np.ndarray, add_self: bool = True) -> np.ndarray:
    A = np.asarray(A, dtype=float)
    B = A.copy()
    if add_self:
        B = B + np.eye(B.shape[0])
    deg = np.maximum(B.sum(axis=1), 1e-12)
    inv = 1.0 / np.sqrt(deg)
    return inv[:, None] * B * inv[None, :]


def graph_uncertainty_matrix(r: np.ndarray, Ahat: np.ndarray, kappa: float) -> np.ndarray:
    r = np.asarray(r, dtype=float)
    rbar = max(float(r.mean()), 1e-12)
    W = np.diag(r / rbar)
    B = np.eye(len(r)) + float(kappa) * np.asarray(Ahat, dtype=float)
    Q = W @ B.T @ B @ W
    return 0.5*(Q + Q.T)
