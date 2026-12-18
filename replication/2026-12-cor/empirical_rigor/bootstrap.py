"""Compute resampling diagnostics for paired policy comparisons."""

from __future__ import annotations
import numpy as np
import pandas as pd


def _moving_block_indices(n: int, block_length: int, rng: np.random.Generator) -> np.ndarray:
    if n < 2:
        return np.arange(n)
    L = max(1, min(int(block_length), n))
    starts = rng.integers(0, n - L + 1, size=int(np.ceil(n / L)))
    return np.concatenate([np.arange(s, s + L) for s in starts])[:n]


def moving_block_mean_ci(x: np.ndarray, block_length: int = 18, reps: int = 999,
                         seed: int = 20260902) -> tuple[float, float, float]:
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    vals = np.empty(reps)
    for r in range(reps):
        idx = _moving_block_indices(len(x), block_length, rng)
        vals[r] = x[idx].mean()
    return float(x.mean()), float(np.quantile(vals, .025)), float(np.quantile(vals, .975))


def white_reality_check(candidate_costs: np.ndarray, benchmark_cost: np.ndarray, *,
                        block_length: int = 18, reps: int = 499, seed: int = 20260903) -> dict:
    """White-style reality check for best benchmark-minus-candidate mean saving.

    The null is that no candidate has positive expected savings relative to the benchmark.
    A centered moving-block bootstrap approximates the distribution of the maximum searched
    mean under the least-favorable null.
    """
    C = np.asarray(candidate_costs, dtype=float)
    b = np.asarray(benchmark_cost, dtype=float)
    if C.ndim != 2 or C.shape[0] != len(b):
        raise ValueError("candidate_costs must be (n,k) and benchmark_cost length n")
    d = b[:, None] - C
    means = d.mean(axis=0)
    observed = float(np.max(means))
    centered = d - means
    rng = np.random.default_rng(seed)
    boot = np.empty(reps)
    for r in range(reps):
        idx = _moving_block_indices(len(b), block_length, rng)
        boot[r] = float(np.max(centered[idx].mean(axis=0)))
    p = float((1 + np.sum(boot >= observed)) / (reps + 1))
    return {"best_mean_saving_bps": observed, "p_value": p, "reps": int(reps), "block_length": int(block_length)}


def romano_wolf_stepdown(candidate_costs: np.ndarray, benchmark_cost: np.ndarray, names: list[str], *,
                         block_length: int = 18, reps: int = 499, seed: int = 20260904) -> pd.DataFrame:
    """Romano-Wolf-style stepdown adjusted p-values for mean savings.

    Uses moving-block bootstrap max-t statistics to respect serial dependence. This is a
    practical implementation for the controlled experiment, not a substitute for a formal
    asymptotic proof under every market dependence structure.
    """
    C = np.asarray(candidate_costs, dtype=float)
    b = np.asarray(benchmark_cost, dtype=float)
    d = b[:, None] - C
    n, k = d.shape
    means = d.mean(axis=0)
    ses = d.std(axis=0, ddof=1) / np.sqrt(n)
    ses = np.maximum(ses, 1e-12)
    t_obs = means / ses
    order = np.argsort(-t_obs)
    centered = d - means
    rng = np.random.default_rng(seed)
    t_boot = np.empty((reps, k))
    for r in range(reps):
        idx = _moving_block_indices(n, block_length, rng)
        db = centered[idx]
        mb = db.mean(axis=0)
        seb = np.maximum(db.std(axis=0, ddof=1) / np.sqrt(n), 1e-12)
        t_boot[r] = mb / seb
    adj = np.empty(k)
    prev = 0.0
    remaining = list(order)
    for j in order:
        mx = np.max(t_boot[:, remaining], axis=1)
        p = float((1 + np.sum(mx >= t_obs[j])) / (reps + 1))
        p = max(p, prev)
        adj[j] = min(1.0, p)
        prev = adj[j]
        remaining.remove(j)
    return pd.DataFrame({
        "Configuration": names,
        "MeanSaving_bps": means,
        "TStatistic": t_obs,
        "RomanoWolfPValue": adj,
    }).sort_values("MeanSaving_bps", ascending=False).reset_index(drop=True)
