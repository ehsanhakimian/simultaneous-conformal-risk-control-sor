"""Generate synthetic multi-venue observations under the specified liquidity model."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np

FEATURE_NAMES = [
    "spread", "depth", "queue_imbalance", "order_flow", "cancel_intensity",
    "trade_to_order", "volatility", "fee", "latency", "dislocation",
]

@dataclass(frozen=True)
class SimulationConfig:
    n_steps: int = 6000
    n_venues: int = 4
    seed: int = 20260901
    stress_persist: float = 0.92
    calm_persist: float = 0.975
    neighbor_strength: float = 0.16
    correlation_weight: float = 0.42
    noise_multiplier: float = 1.0
    cost_level_shift: float = 0.0


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def simulate_market(cfg: SimulationConfig) -> dict[str, np.ndarray]:
    """Generate the controlled multi-venue data used by the mechanism experiment.

    The generator is intentionally synthetic. It produces a latent two-state liquidity
    regime, cross-venue dependence, heterogeneous fee/latency profiles, capacity limits,
    and heteroskedastic execution-cost noise. No output should be described as exchange data.
    """
    rng = np.random.default_rng(cfg.seed)
    T, m = cfg.n_steps, cfg.n_venues
    if m < 2:
        raise ValueError("n_venues must be at least 2")

    regime = np.zeros(T, dtype=int)
    for t in range(1, T):
        if regime[t-1] == 0:
            regime[t] = 0 if rng.random() < cfg.calm_persist else 1
        else:
            regime[t] = 1 if rng.random() < cfg.stress_persist else 0

    venue_spread = np.linspace(0.46, 0.62, m)
    venue_depth = np.linspace(1.18, 0.92, m)
    venue_fee = np.linspace(0.035, 0.075, m)
    venue_latency = np.linspace(0.78, 1.18, m)

    common_flow = np.zeros(T)
    common_price = np.zeros(T)
    common_vol = np.zeros(T)
    for t in range(1, T):
        common_flow[t] = 0.72 * common_flow[t-1] + rng.normal(0, 0.65 + 0.30*regime[t])
        common_price[t] = 0.38 * common_price[t-1] + rng.normal(0, 0.45 + 0.55*regime[t])
        common_vol[t] = 0.70 * common_vol[t-1] + abs(rng.normal(0, 0.35 + 0.45*regime[t]))

    X = np.empty((T, m, len(FEATURE_NAMES)), dtype=float)
    eps_venue = rng.normal(size=(T, m, 7))
    for i in range(m):
        flow = 0.80 * common_flow + 0.55 * eps_venue[:, i, 0]
        qimb = np.tanh(0.55 * common_flow + 0.65 * eps_venue[:, i, 1])
        vol = 0.48 + 0.38*regime + 0.22*common_vol + 0.08*np.abs(eps_venue[:, i, 2])
        spread = venue_spread[i] + 0.26*regime + 0.22*vol + 0.055*np.abs(flow) + 0.035*eps_venue[:, i, 3]
        depth = venue_depth[i] * np.exp(-0.28*regime - 0.24*vol + 0.13*eps_venue[:, i, 4])
        cancel = _sigmoid(-1.25 + 1.15*regime + 0.48*np.abs(flow) + 0.35*eps_venue[:, i, 5])
        tto = 0.18 + 0.16*cancel + 0.04*np.abs(flow) + 0.025*rng.normal(size=T)
        latency = venue_latency[i] * np.exp(0.17*regime + 0.10*np.abs(common_price) + 0.07*eps_venue[:, i, 6])
        disloc = 0.22*common_price + 0.09*flow + rng.normal(0, 0.08 + 0.08*regime, size=T)
        fee = np.full(T, venue_fee[i])
        X[:, i, :] = np.column_stack([spread, depth, qimb, flow, cancel, tto, vol, fee, latency, disloc])

    # Dynamic similarity network for the controlled mechanism. The covariance structure
    # changes with observable cross-venue microstructure rather than with the hidden regime label.
    graph_cols = (0, 1, 3, 8, 9)
    graph_scales = np.array([0.45, 0.55, 1.25, 0.50, 0.35])
    dynamic_kernel = np.empty((T, m, m))
    z = np.empty((T, m))
    iid = rng.normal(size=(T, m))
    for t in range(T):
        gz = X[t][:, graph_cols].copy()
        gz[:, 1] = np.log(np.maximum(gz[:, 1], 1e-6))
        gz = gz / graph_scales
        diff = gz[:, None, :] - gz[None, :, :]
        d2 = np.mean(diff*diff, axis=2)
        K = np.exp(-0.5*d2)
        cw = float(np.clip(cfg.correlation_weight, 0.0, 0.95))
        cov = (1.0-cw)*np.eye(m) + cw*K
        dynamic_kernel[t] = K
        z[t] = np.linalg.cholesky(cov + 1e-10*np.eye(m)) @ iid[t]

    spread = X[:, :, 0]
    depth = X[:, :, 1]
    qimb = X[:, :, 2]
    flow = X[:, :, 3]
    cancel = X[:, :, 4]
    vol = X[:, :, 6]
    fee = X[:, :, 7]
    latency = X[:, :, 8]
    disloc = X[:, :, 9]

    # Cost target in basis points. Coefficients are fixed by the generator; learning
    # never receives the latent regime label or these coefficients.
    depth_term = 1.0 / np.maximum(depth, 0.20)
    mean_cost = (
        0.22 + 0.54*spread + 0.30*fee + 0.13*vol + 0.13*cancel
        + 0.055*latency + 0.07*np.abs(disloc) + 0.035*np.abs(flow)
        + 0.028*depth_term - 0.025*qimb
    )
    neighbor_pressure = np.empty_like(mean_cost)
    for t in range(T):
        A = dynamic_kernel[t].copy()
        np.fill_diagonal(A, 0.0)
        rowsum = np.maximum(A.sum(axis=1, keepdims=True), 1e-12)
        neighbor_pressure[t] = float(cfg.neighbor_strength) * ((A/rowsum) @ mean_cost[t])
    mean_cost = mean_cost + neighbor_pressure + float(cfg.cost_level_shift)
    noise_scale = (0.105 + 0.105*regime[:, None] + 0.050*vol + 0.045*cancel + 0.035*np.abs(disloc))
    noise_scale = float(cfg.noise_multiplier) * noise_scale
    Y = mean_cost + noise_scale * z

    # Capacity as a fraction of unit parent quantity; always repair feasibility.
    depth_share = depth / depth.sum(axis=1, keepdims=True)
    capacity = 0.10 + 0.95*depth_share + 0.10*(1.0-cancel) - 0.05*regime[:, None]
    capacity = np.clip(capacity, 0.12, 0.72)
    sums = capacity.sum(axis=1)
    bad = sums < 1.0
    capacity[bad] = capacity[bad] / sums[bad, None] * 1.02
    capacity = np.minimum(capacity, 1.0)

    impact_diag = 0.065 + 0.10*vol + 0.05*depth_term + 0.03*regime[:, None]

    return {
        "features": X,
        "cost": Y,
        "latent_mean_cost": mean_cost,
        "regime": regime,
        "capacity": capacity,
        "impact_diag": impact_diag,
        "structural_corr": dynamic_kernel.mean(axis=0),
        "feature_names": np.array(FEATURE_NAMES, dtype=object),
    }
