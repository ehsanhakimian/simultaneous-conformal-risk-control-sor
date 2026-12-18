"""Compute statistical summaries for repeated simulation experiments."""

from __future__ import annotations

import numpy as np
import pandas as pd


def moving_block_bootstrap_diff(
    x: np.ndarray,
    y: np.ndarray,
    block: int = 30,
    reps: int = 2000,
    seed: int = 12345,
) -> dict[str, float]:
    """Bootstrap the paired mean cost difference ``x - y`` with moving blocks."""
    difference = np.asarray(x) - np.asarray(y)
    n = len(difference)
    block = min(max(2, int(block)), n)
    rng = np.random.default_rng(seed)
    starts = np.arange(0, n - block + 1)
    values = np.empty(reps)
    nblocks = int(np.ceil(n / block))

    for b in range(reps):
        sample = np.concatenate(
            [difference[s : s + block] for s in rng.choice(starts, nblocks, replace=True)]
        )[:n]
        values[b] = sample.mean()

    low, high = np.quantile(values, [0.025, 0.975])
    left = int(np.sum(values <= 0))
    right = int(np.sum(values >= 0))

    # The plus-one Monte Carlo correction avoids reporting an artificial exact zero.
    p_two_sided = min(1.0, 2.0 * (min(left, right) + 1) / (reps + 1))
    return {
        "mean_diff": float(difference.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
        "p_two_sided": float(p_two_sided),
    }


def bootstrap_table(
    costs: dict[str, np.ndarray],
    benchmark: str = "ConformalDiag",
) -> pd.DataFrame:
    """Build a paired-bootstrap summary for every policy against one benchmark."""
    rows = []
    for name, values in costs.items():
        if name == benchmark:
            continue
        summary = moving_block_bootstrap_diff(values, costs[benchmark])
        rows.append({"Policy": name, "Benchmark": benchmark, **summary})
    return pd.DataFrame(rows)
