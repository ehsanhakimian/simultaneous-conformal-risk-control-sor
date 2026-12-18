"""Evaluate forecasting and allocation through chronological splits."""

from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "empirical_validation"))

from gcsor.conformal import SimultaneousConformal, uncertainty_scale
from gcsor.data import SimulationConfig, simulate_market
from gcsor.backtest import build_adjacencies
from gcsor.model import GraphDiffusionRegressor
from run_empirical_validation import residual_covariance, tune_eta, run_policy_set


def _metrics(z: np.ndarray) -> tuple[float,float,float]:
    return float(z.mean()), float(z.std(ddof=1)), float(np.quantile(z,.95))


def run_walk_forward(seed: int = 20260901) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Construct seven expanding-origin folds with separate fit, calibration, validation, and test blocks."""
    ds = simulate_market(SimulationConfig(n_steps=3600, seed=seed))
    X, Y = ds["features"], ds["cost"]
    # Start with 1200 observations, then roll the origin by 300. Each fold has
    # dedicated calibration, validation and test blocks and an expanding fit window.
    fold_ends = [1800, 2100, 2400, 2700, 3000, 3300, 3600]
    rows, meta = [], []
    for f, end in enumerate(fold_ends, 1):
        test = slice(end-60, end)
        val = slice(end-120, end-60)
        cal = slice(end-360, end-120)
        train = slice(0, end-360)
        if train.stop < 600:
            raise RuntimeError("walk-forward training window too short")
        model = GraphDiffusionRegressor(alpha=8.0).fit(X[train], Y[train])
        pred = model.predict(X[:end])
        A = build_adjacencies(X[:end])
        scale = uncertainty_scale(X[:end], A)
        conf = SimultaneousConformal(alpha=.10).fit(Y[cal], pred[cal], scale[cal])
        half = conf.half_width(scale)
        Sigma = residual_covariance(Y[cal] - pred[cal])
        eta, _ = tune_eta(Y[val], pred[val], ds["capacity"][val], ds["impact_diag"][val], Sigma)
        # Tune lambda on validation only; kappa fixed before final test.
        best = None
        for lam in [0.0, .05, .10, .20, .40, .80]:
            z=[]
            for t in range(val.start, val.stop, 5):
                from gcsor.graph import adjacency_from_features, normalize_adjacency, graph_uncertainty_matrix
                from gcsor.router import solve_box_qp
                A_t=normalize_adjacency(adjacency_from_features(X[t])); Q=graph_uncertainty_matrix(half[t], A_t, .40)
                u=solve_box_qp(pred[t]+half[t], np.diag(ds["impact_diag"][t])+2.0*lam*Q, ds["capacity"][t])
                z.append(float(Y[t]@u+0.5*np.sum(ds["impact_diag"][t]*u*u)))
            z=np.asarray(z)
            crit = float(z.mean()+2*z.std(ddof=1))
            if best is None or crit < best[0]:
                best = (crit, lam)
        lam = float(best[1])
        costs, alloc = run_policy_set(X[test], Y[test], pred[test], half[test], ds["capacity"][test],
                                      ds["impact_diag"][test], lam=lam, kappa=.40, Sigma=Sigma, eta=eta)
        cov = conf.coverage(Y[test], pred[test], half[test])[0]
        for name, z in costs.items():
            mean, sd, p95 = _metrics(z)
            rows.append({"Fold": f, "Policy": name, "N": len(z), "MeanCost_bps": mean,
                         "SDCost_bps": sd, "P95Cost_bps": p95,
                         "MeanMaxShare": float(np.mean(np.max(alloc[name],axis=1))),
                         "SimultaneousCoverage": float(cov), "SelectedLambda": lam, "SelectedEta": eta})
        meta.append({"Fold": f, "TrainStart": train.start, "TrainEndExclusive": train.stop,
                     "CalStart": cal.start, "CalEndExclusive": cal.stop,
                     "ValStart": val.start, "ValEndExclusive": val.stop,
                     "TestStart": test.start, "TestEndExclusive": test.stop,
                     "SelectedLambda": lam, "SelectedEta": eta, "SimultaneousCoverage": float(cov)})
    return pd.DataFrame(rows), pd.DataFrame(meta)
