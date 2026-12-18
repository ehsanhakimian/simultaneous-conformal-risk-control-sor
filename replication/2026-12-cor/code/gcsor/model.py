"""Fit the venue-cost prediction model from training observations."""

from __future__ import annotations
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from .graph import adjacency_from_features, normalize_adjacency

class GraphDiffusionRegressor:
    """Graph-augmented cost regressor used in the controlled predictor study.

    The model concatenates own-venue features with one-hop and two-hop graph-diffused
    features, then fits a regularized linear map. This isolates the paper's relational
    uncertainty/control contribution from deep-network tuning and is intentionally easier
    to audit than an end-to-end policy network.
    """
    def __init__(self, alpha: float = 8.0):
        self.alpha = float(alpha)
        self.scaler = StandardScaler()
        self.model = Ridge(alpha=self.alpha, fit_intercept=True)
        self.n_venues_: int | None = None

    def _design(self, X: np.ndarray) -> np.ndarray:
        T, m, p = X.shape
        rows = []
        eye = np.eye(m)
        for t in range(T):
            A = normalize_adjacency(adjacency_from_features(X[t]))
            g1 = A @ X[t]
            g2 = A @ g1
            rows.append(np.hstack([X[t], g1, g2, eye]))
        return np.vstack(rows)

    def fit(self, X: np.ndarray, Y: np.ndarray) -> "GraphDiffusionRegressor":
        X, Y = np.asarray(X), np.asarray(Y)
        self.n_venues_ = X.shape[1]
        D = self._design(X)
        Ds = self.scaler.fit_transform(D)
        self.model.fit(Ds, Y.reshape(-1))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.n_venues_ is None:
            raise RuntimeError("fit must be called before predict")
        D = self._design(np.asarray(X))
        pred = self.model.predict(self.scaler.transform(D))
        return pred.reshape(len(X), self.n_venues_)
