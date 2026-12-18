"""Summarize costs, concentration and allocation changes."""

from __future__ import annotations
import numpy as np
import pandas as pd


def cvar(x: np.ndarray, q: float = 0.95) -> float:
    threshold = np.quantile(x, q)
    tail = x[x >= threshold]
    return float(tail.mean())


def summarize_costs(costs: dict[str, np.ndarray], allocations: dict[str, np.ndarray]) -> pd.DataFrame:
    rows = []
    for name, x in costs.items():
        a = allocations[name]
        w = a / np.maximum(a.sum(axis=1, keepdims=True), 1e-12)
        safe = np.clip(w, 1e-15, None)
        entropy = -np.sum(w*np.log(safe), axis=1)
        rows.append({
            "Policy": name,
            "Mean": float(np.mean(x)), "SD": float(np.std(x, ddof=1)),
            "P95": float(np.quantile(x, .95)), "CVaR95": cvar(x),
            "MaxShare": float(np.mean(np.max(w,axis=1))), "Entropy": float(np.mean(entropy)),
        })
    return pd.DataFrame(rows).sort_values("Mean").reset_index(drop=True)


def risk_adjusted(summary: pd.DataFrame, taus=(0.5,1.0,2.0,3.0)) -> pd.DataFrame:
    out = summary[["Policy"]].copy()
    for tau in taus:
        out[f"tau_{tau:g}"] = summary["Mean"] + tau*summary["SD"]
    return out
