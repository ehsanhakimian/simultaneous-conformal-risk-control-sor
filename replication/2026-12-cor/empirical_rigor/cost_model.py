"""Evaluate modeled execution-cost components."""

from __future__ import annotations
import numpy as np
import pandas as pd


def common_shocks(n: int, m: int, seed: int = 20260905) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        "slippage": rng.normal(size=(n, m)),
        "adverse": rng.normal(size=(n, m)),
        "latency": rng.normal(size=(n, m)),
    }


def cost_components(X: np.ndarray, allocations: np.ndarray, participation: float,
                    shock: dict[str, np.ndarray]) -> pd.DataFrame:
    """Decompose the synthetic execution-cost stress model into basis-point components.

    X feature order follows gcsor.data.FEATURE_NAMES. Coefficients are deliberately
    synthetic and must not be interpreted as calibrated exchange fee/impact estimates.
    """
    X = np.asarray(X, float); u = np.asarray(allocations, float)
    if X.shape[:2] != u.shape:
        raise ValueError("allocation shape must match first two feature dimensions")
    spread, depth, flow, cancel, vol, fee, latency, disloc = (
        X[:,:,0], X[:,:,1], X[:,:,3], X[:,:,4], X[:,:,6], X[:,:,7], X[:,:,8], X[:,:,9]
    )
    p = float(participation)
    half_spread = np.sum(u * (0.50 * spread), axis=1)
    explicit_fees = np.sum(u * fee, axis=1)
    # Convex participation-sensitive impact: concentration and shallow depth both matter.
    nonlinear_impact = np.sum((u*u) * (0.55*p + 1.35*p*p) / np.maximum(depth, .20), axis=1)
    latency_cost = np.sum(u * (0.012*latency + 0.004*np.maximum(shock["latency"], -2.5)), axis=1)
    adverse = np.sum(u * (0.018*vol + 0.012*cancel + 0.007*np.abs(flow) + 0.004*np.abs(disloc)
                          + 0.005*np.maximum(shock["adverse"], -2.5)), axis=1)
    slippage = np.sum(u * (0.010 + 0.006*vol) * np.abs(shock["slippage"]), axis=1)
    total = half_spread + explicit_fees + nonlinear_impact + latency_cost + adverse + slippage
    return pd.DataFrame({
        "HalfSpread_bps": half_spread,
        "ExplicitFees_bps": explicit_fees,
        "NonlinearImpact_bps": nonlinear_impact,
        "Latency_bps": latency_cost,
        "AdverseSelection_bps": adverse,
        "StochasticSlippage_bps": slippage,
        "TotalStressCost_bps": total,
    })
