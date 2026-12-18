"""Summarize costs, concentration and allocation changes."""

from __future__ import annotations
import numpy as np


def execution_savings_metrics(policy_cost: np.ndarray, benchmark_cost: np.ndarray) -> dict[str, float]:
    """Risk diagnostics on benchmark-minus-policy execution savings.

    These are *not* portfolio-return ratios.  They are dimensionless summaries of a
    cost-saving series and are intentionally left unannualized.
    """
    p = np.asarray(policy_cost, dtype=float)
    b = np.asarray(benchmark_cost, dtype=float)
    if p.shape != b.shape or p.ndim != 1:
        raise ValueError("policy_cost and benchmark_cost must be equal-length 1D arrays")
    s = b - p
    mean = float(np.mean(s))
    sd = float(np.std(s, ddof=1))
    downside = s[s < 0]
    downside_sd = float(np.std(downside, ddof=1)) if len(downside) > 1 else float("nan")
    sharpe = mean / sd if sd > 0 else float("nan")
    sortino = mean / downside_sd if downside_sd > 0 else float("nan")
    cumulative = np.cumsum(s)
    running_peak = np.maximum.accumulate(np.r_[0.0, cumulative])
    drawdown = np.r_[0.0, cumulative] - running_peak
    mdd = float(np.min(drawdown))
    return {
        "MeanSaving_bps": mean,
        "SDSaving_bps": sd,
        "HitRate": float(np.mean(s > 0)),
        "SharpeStyle": sharpe,
        "InformationRatioStyle": sharpe,
        "SortinoStyle": sortino,
        "CumulativeSavingsMDD_bps": mdd,
    }
