"""Validation routines for the theorem-linked diagnostics and robustness experiments.

The validation workflow is kept separate from the core routing implementation. It covers:
1) predictive ablations;
2) literature-inspired risk-routing baselines;
3) proposition-level numerical diagnostics;
4) multi-seed Monte Carlo robustness;
5) out-of-distribution stress testing, including an adaptive conformal extension;
6) graph-signal identification and topology falsification;
7) venue-count scalability profiling.

All generated outputs are written under results/empirical_validation and data/empirical_validation.
No proprietary market data are required. Results must be described as controlled simulation evidence.
"""

from __future__ import annotations
import argparse
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "code"))

from gcsor.backtest import build_adjacencies  # noqa: E402
from gcsor.conformal import SimultaneousConformal, uncertainty_scale  # noqa: E402
from gcsor.data import SimulationConfig, simulate_market  # noqa: E402
from gcsor.graph import adjacency_from_features, graph_uncertainty_matrix, normalize_adjacency  # noqa: E402
from gcsor.metrics import summarize_costs  # noqa: E402
from gcsor.model import GraphDiffusionRegressor  # noqa: E402
from gcsor.router import execution_proxy_decision_regret_bound, route_equal, route_greedy, solve_box_qp  # noqa: E402


class OwnVenueRidge:
    """Fit pooled ridge regression to own-venue features and venue indicators only."""

    def __init__(self, alpha: float = 8.0):
        self.alpha = float(alpha)
        self.scaler = StandardScaler()
        self.model = Ridge(alpha=self.alpha)
        self.n_venues: int | None = None

    def _design(self, X: np.ndarray) -> np.ndarray:
        T, m, _ = X.shape
        venue = np.tile(np.eye(m), (T, 1))
        return np.hstack([X.reshape(T * m, -1), venue])

    def fit(self, X: np.ndarray, Y: np.ndarray) -> "OwnVenueRidge":
        self.n_venues = X.shape[1]
        D = self._design(X)
        self.model.fit(self.scaler.fit_transform(D), Y.reshape(-1))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.n_venues is None:
            raise RuntimeError("fit before predict")
        p = self.model.predict(self.scaler.transform(self._design(X)))
        return p.reshape(len(X), self.n_venues)


class PooledRandomForest:
    """Use a nonlinear own-venue predictor as a predictive ablation only."""

    def __init__(self, n_estimators: int = 120, seed: int = 431):
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            min_samples_leaf=8,
            max_features=0.7,
            n_jobs=-1,
            random_state=seed,
        )
        self.n_venues: int | None = None

    @staticmethod
    def _design(X: np.ndarray) -> np.ndarray:
        T, m, _ = X.shape
        venue = np.tile(np.eye(m), (T, 1))
        return np.hstack([X.reshape(T * m, -1), venue])

    def fit(self, X: np.ndarray, Y: np.ndarray) -> "PooledRandomForest":
        self.n_venues = X.shape[1]
        self.model.fit(self._design(X), Y.reshape(-1))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.n_venues is None:
            raise RuntimeError("fit before predict")
        return self.model.predict(self._design(X)).reshape(len(X), self.n_venues)


def slices(T: int) -> dict[str, slice]:
    a = int(0.50 * T)
    b = int(0.70 * T)
    c = int(0.85 * T)
    return {"train": slice(0, a), "cal": slice(a, b), "val": slice(b, c), "test": slice(c, T)}


def realized_cost(y: np.ndarray, impact: np.ndarray, u: np.ndarray) -> float:
    return float(y @ u + 0.5 * np.sum(impact * u * u))


def residual_covariance(residuals: np.ndarray) -> np.ndarray:
    S = np.cov(np.asarray(residuals).T, ddof=1)
    if np.ndim(S) == 0:
        S = np.array([[float(S)]])
    diag = np.diag(np.diag(S))
    # Apply mild diagonal shrinkage to stabilize the covariance comparator while retaining cross-venue correlation.
    S = 0.85 * S + 0.15 * diag + 1e-8 * np.eye(S.shape[0])
    return 0.5 * (S + S.T)


def tune_eta(
    y: np.ndarray,
    pred: np.ndarray,
    cap: np.ndarray,
    impact: np.ndarray,
    Sigma: np.ndarray,
    tau: float = 2.0,
) -> tuple[float, pd.DataFrame]:
    rows = []
    for eta in [0.0, 0.02, 0.05, 0.10, 0.20, 0.40, 0.80, 1.60]:
        costs = []
        for t in range(len(y)):
            u = solve_box_qp(pred[t], np.diag(impact[t]) + 2.0 * eta * Sigma, cap[t])
            costs.append(realized_cost(y[t], impact[t], u))
        z = np.asarray(costs)
        rows.append(
            {
                "eta": eta,
                "mean": float(z.mean()),
                "sd": float(z.std(ddof=1)),
                "criterion_mean_plus_2sd": float(z.mean() + tau * z.std(ddof=1)),
            }
        )
    df = pd.DataFrame(rows).sort_values("criterion_mean_plus_2sd").reset_index(drop=True)
    return float(df.loc[0, "eta"]), df


def run_policy_set(
    X: np.ndarray,
    y: np.ndarray,
    pred: np.ndarray,
    half: np.ndarray,
    cap: np.ndarray,
    impact: np.ndarray,
    *,
    lam: float,
    kappa: float,
    Sigma: np.ndarray,
    eta: float,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    names = ["GraphMean", "ConformalDiag", "ResidualMV", "SC-PSD", "Greedy", "Equal"]
    costs = {n: np.empty(len(y)) for n in names}
    alloc = {n: np.empty_like(y) for n in names}
    for t in range(len(y)):
        H = np.diag(impact[t])
        A = normalize_adjacency(adjacency_from_features(X[t]))
        Q = graph_uncertainty_matrix(half[t], A, kappa)
        alloc["GraphMean"][t] = solve_box_qp(pred[t], H, cap[t])
        alloc["ConformalDiag"][t] = solve_box_qp(pred[t] + half[t], H, cap[t])
        alloc["ResidualMV"][t] = solve_box_qp(pred[t], H + 2.0 * eta * Sigma, cap[t])
        alloc["SC-PSD"][t] = solve_box_qp(pred[t] + half[t], H + 2.0 * lam * Q, cap[t])
        alloc["Greedy"][t] = route_greedy(pred[t], cap[t])
        alloc["Equal"][t] = route_equal(cap[t])
        for n in names:
            costs[n][t] = realized_cost(y[t], impact[t], alloc[n][t])
    return costs, alloc


def predictive_ablation(ds: dict[str, np.ndarray], out_tables: Path) -> pd.DataFrame:
    X, Y = ds["features"], ds["cost"]
    sl = slices(len(X))
    models = {
        "OwnVenueRidge": OwnVenueRidge(alpha=8.0),
        "GraphDiffusionRidge": GraphDiffusionRegressor(alpha=8.0),
        "PooledRandomForest": PooledRandomForest(n_estimators=120),
    }
    rows = []
    for name, model in models.items():
        t0 = time.perf_counter()
        model.fit(X[sl["train"]], Y[sl["train"]])
        fit_sec = time.perf_counter() - t0
        t0 = time.perf_counter()
        pred = model.predict(X[sl["test"]])
        pred_sec = time.perf_counter() - t0
        err = Y[sl["test"]] - pred
        rows.append(
            {
                "Predictor": name,
                "MAE_bps": float(np.mean(np.abs(err))),
                "RMSE_bps": float(np.sqrt(np.mean(err * err))),
                "Bias_bps": float(np.mean(err)),
                "FitSeconds": fit_sec,
                "PredictSeconds": pred_sec,
            }
        )
    df = pd.DataFrame(rows).sort_values("MAE_bps").reset_index(drop=True)
    df.to_csv(out_tables / "predictive_ablation.csv", index=False)
    return df


def base_pipeline(seed: int = 20260901, steps: int = 3600):
    ds = simulate_market(SimulationConfig(n_steps=steps, seed=seed))
    X, Y = ds["features"], ds["cost"]
    sl = slices(len(X))
    model = GraphDiffusionRegressor(alpha=8.0).fit(X[sl["train"]], Y[sl["train"]])
    pred = model.predict(X)
    Ahat = build_adjacencies(X)
    scale = uncertainty_scale(X, Ahat)
    conf = SimultaneousConformal(alpha=0.10).fit(Y[sl["cal"]], pred[sl["cal"]], scale[sl["cal"]])
    half = conf.half_width(scale)
    Sigma = residual_covariance(Y[sl["cal"]] - pred[sl["cal"]])
    eta, eta_grid = tune_eta(
        Y[sl["val"]], pred[sl["val"]], ds["capacity"][sl["val"]], ds["impact_diag"][sl["val"]], Sigma
    )
    return ds, sl, model, pred, Ahat, scale, conf, half, Sigma, eta, eta_grid


def benchmark_primary(out_tables: Path, out_data: Path) -> tuple[pd.DataFrame, dict]:
    ds, sl, model, pred, Ahat, scale, conf, half, Sigma, eta, eta_grid = base_pipeline()
    eta_grid.to_csv(out_tables / "residual_mv_tuning.csv", index=False)
    costs, alloc = run_policy_set(
        ds["features"][sl["test"]],
        ds["cost"][sl["test"]],
        pred[sl["test"]],
        half[sl["test"]],
        ds["capacity"][sl["test"]],
        ds["impact_diag"][sl["test"]],
        lam=0.20,
        kappa=0.40,
        Sigma=Sigma,
        eta=eta,
    )
    summary = summarize_costs(costs, alloc)
    summary.to_csv(out_tables / "expanded_primary_benchmarks.csv", index=False)
    raw = pd.DataFrame({"test_index": np.arange(sl["test"].start, len(ds["cost"])), "regime": ds["regime"][sl["test"]]})
    for n, z in costs.items():
        raw[f"cost_{n}"] = z
    raw.to_csv(out_data / "expanded_primary_costs.csv", index=False)
    diag = {
        "selected_residual_mv_eta": eta,
        "gc_lambda": 0.20,
        "gc_kappa": 0.40,
        "simultaneous_coverage": conf.coverage(ds["cost"][sl["test"]], pred[sl["test"]], half[sl["test"]])[0],
        "qhat": conf.qhat_,
    }
    return summary, diag


def proposition_diagnostics(out_tables: Path, out_figs: Path) -> dict:
    ds, sl, model, pred, Ahat, scale, conf, half, Sigma, eta, _ = base_pipeline()
    X, Y = ds["features"], ds["cost"]
    te = sl["test"]

    # Numerical check for Proposition 1 across several nominal coverage levels.
    cov_rows = []
    cov_seeds = [101, 211, 307, 401, 503, 601, 701, 809, 907, 1009, 1201, 1409, 1601, 1801, 2003]
    for alpha in [0.05, 0.10, 0.20]:
        for seed in cov_seeds:
            d = simulate_market(SimulationConfig(n_steps=1800, seed=seed))
            sx = slices(1800)
            md = GraphDiffusionRegressor(alpha=8.0).fit(d["features"][sx["train"]], d["cost"][sx["train"]])
            pp = md.predict(d["features"])
            aa = build_adjacencies(d["features"])
            ss = uncertainty_scale(d["features"], aa)
            cc = SimultaneousConformal(alpha=alpha).fit(d["cost"][sx["cal"]], pp[sx["cal"]], ss[sx["cal"]])
            hh = cc.half_width(ss)
            cv, _ = cc.coverage(d["cost"][sx["test"]], pp[sx["test"]], hh[sx["test"]])
            cov_rows.append({"alpha": alpha, "nominal_coverage": 1-alpha, "seed": seed, "coverage": cv})
    covdf = pd.DataFrame(cov_rows)
    covsum = covdf.groupby(["alpha", "nominal_coverage"]).agg(
        mean_coverage=("coverage", "mean"), sd_coverage=("coverage", "std"), min_coverage=("coverage", "min"), max_coverage=("coverage", "max")
    ).reset_index()
    covdf.to_csv(out_tables / "prop1_coverage_by_seed.csv", index=False)
    covsum.to_csv(out_tables / "prop1_coverage_summary.csv", index=False)

    # Evaluate Propositions 2 and 3 and the stability theorem on the fixed test sample.
    min_eigs, feas_err, cap_viol, robust_violation, stability_ratio, stability_bound = [], [], [], [], [], []
    decision_regret_rows = []
    rng = np.random.default_rng(9901)
    frontier_viol_r = 0
    frontier_viol_f = 0
    frontier_total = 0
    frontier_rows = []
    lambdas = [0.0, 0.02, 0.05, 0.10, 0.20, 0.40, 0.80]
    for tt, t in enumerate(range(te.start, te.stop)):
        H = np.diag(ds["impact_diag"][t])
        A = Ahat[t]
        Q = graph_uncertainty_matrix(half[t], A, 0.40)
        M = H + 2.0 * 0.20 * Q
        eig = float(np.linalg.eigvalsh(M).min())
        min_eigs.append(eig)
        c = pred[t] + half[t]
        u = solve_box_qp(c, M, ds["capacity"][t])
        feas_err.append(abs(float(u.sum()) - 1.0))
        cap_viol.append(float(np.max(np.maximum(u-ds["capacity"][t], 0.0))))
        linear_real = float(Y[t] @ u)
        linear_upper = float((pred[t] + half[t]) @ u)
        robust_violation.append(int(linear_real > linear_upper + 1e-10))

        # Check the execution-proxy loss bound on the simultaneous rectangle event.
        # The comparison uses the full-information oracle route with beta=1 and
        # lambda=0.20, matching the theorem audit reported in the manuscript.
        u_oracle = solve_box_qp(Y[t], H, ds["capacity"][t])
        sc_proxy_cost = realized_cost(Y[t], ds["impact_diag"][t], u)
        oracle_proxy_cost = realized_cost(Y[t], ds["impact_diag"][t], u_oracle)
        proxy_regret = sc_proxy_cost - oracle_proxy_cost
        covered = bool(np.all(np.abs(Y[t] - pred[t]) <= half[t] + 1e-12))
        bound = execution_proxy_decision_regret_bound(half[t], u_oracle, Q, lam=0.20, beta=1.0)
        decision_regret_rows.append({
            "time": t, "covered": covered, "proxy_regret": proxy_regret,
            "decision_regret_bound": bound,
            "slack": bound - proxy_regret,
            "violation_on_covered_event": bool(covered and proxy_regret > bound + 2e-8),
        })

        dc = rng.normal(size=len(u))
        dc = 1e-3 * dc / max(np.linalg.norm(dc), 1e-12)
        up = solve_box_qp(c + dc, M, ds["capacity"][t])
        ratio = float(np.linalg.norm(up-u) / np.linalg.norm(dc))
        stability_ratio.append(ratio)
        stability_bound.append(1.0 / eig)

        # Check Proposition 5 on a fixed representative subset to keep runtime bounded.
        if tt % 5 == 0:
            fvals, rvals = [], []
            for lam in lambdas:
                ul = solve_box_qp(c, H + 2.0 * lam * Q, ds["capacity"][t])
                f = float(c @ ul + 0.5 * ul @ H @ ul)
                r = float(ul @ Q @ ul)
                fvals.append(f); rvals.append(r)
                frontier_rows.append({"time": t, "lambda": lam, "base_objective": f, "graph_risk": r})
            frontier_total += len(lambdas)-1
            frontier_viol_r += sum(rvals[i+1] > rvals[i] + 2e-7 for i in range(len(rvals)-1))
            frontier_viol_f += sum(fvals[i+1] < fvals[i] - 2e-7 for i in range(len(fvals)-1))

    front = pd.DataFrame(frontier_rows)
    front.to_csv(out_tables / "prop5_frontier_diagnostics.csv", index=False)
    pd.DataFrame({
        "min_eigenvalue": min_eigs,
        "quantity_error": feas_err,
        "capacity_violation": cap_viol,
        "robust_bound_violation": robust_violation,
        "stability_ratio": stability_ratio,
        "theoretical_bound": stability_bound,
    }).to_csv(out_tables / "prop2_prop3_stability_diagnostics.csv", index=False)
    decision_df = pd.DataFrame(decision_regret_rows)
    decision_df.to_csv(out_tables / "execution_proxy_decision_regret_diagnostics.csv", index=False)


    result = {
        "prop1_mean_abs_coverage_gap": float(np.mean(np.abs(covsum["mean_coverage"] - covsum["nominal_coverage"]))),
        "prop2_min_hessian_eigenvalue": float(np.min(min_eigs)),
        "prop2_max_quantity_error": float(np.max(feas_err)),
        "prop2_max_capacity_violation": float(np.max(cap_viol)),
        "prop3_test_bound_violation_rate": float(np.mean(robust_violation)),
        "decision_regret_covered_fraction": float(decision_df["covered"].mean()),
        "decision_regret_covered_violation_rate": float(decision_df.loc[decision_df["covered"], "violation_on_covered_event"].mean()),
        "decision_regret_min_covered_slack": float(decision_df.loc[decision_df["covered"], "slack"].min()),
        "decision_regret_mean_covered_bound": float(decision_df.loc[decision_df["covered"], "decision_regret_bound"].mean()),
        "decision_regret_mean_covered_proxy_regret": float(decision_df.loc[decision_df["covered"], "proxy_regret"].mean()),
        "stability_max_ratio_over_bound": float(np.max(np.asarray(stability_ratio) / np.asarray(stability_bound))),
        "prop5_graph_risk_monotonicity_violations": int(frontier_viol_r),
        "prop5_base_cost_monotonicity_violations": int(frontier_viol_f),
        "prop5_total_adjacent_checks": int(frontier_total),
    }
    (out_tables / "proposition_diagnostics_summary.json").write_text(json.dumps(result, indent=2))
    return result


def multi_seed_routing(out_tables: Path, out_figs: Path, seeds: list[int], steps: int = 1800) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for seed in seeds:
        ds = simulate_market(SimulationConfig(n_steps=steps, seed=seed))
        X, Y = ds["features"], ds["cost"]
        sl = slices(steps)
        model = GraphDiffusionRegressor(alpha=8.0).fit(X[sl["train"]], Y[sl["train"]])
        pred = model.predict(X)
        A = build_adjacencies(X)
        scale = uncertainty_scale(X, A)
        conf = SimultaneousConformal(alpha=0.10).fit(Y[sl["cal"]], pred[sl["cal"]], scale[sl["cal"]])
        half = conf.half_width(scale)
        Sigma = residual_covariance(Y[sl["cal"]] - pred[sl["cal"]])
        # Hold the residual-MV penalty at the value chosen on the primary validation set.
        # Re-tuning inside each Monte Carlo seed would mix robustness assessment with
        # another round of hyperparameter selection.
        eta = 1.60
        costs, alloc = run_policy_set(X[sl["test"]], Y[sl["test"]], pred[sl["test"]], half[sl["test"]], ds["capacity"][sl["test"]], ds["impact_diag"][sl["test"]], lam=0.20, kappa=0.40, Sigma=Sigma, eta=eta)
        sm = summarize_costs(costs, alloc)
        cov, _ = conf.coverage(Y[sl["test"]], pred[sl["test"]], half[sl["test"]])
        for _, r in sm.iterrows():
            rows.append({"seed": seed, "Policy": r.Policy, "Mean": r.Mean, "SD": r.SD, "P95": r.P95, "CVaR95": r.CVaR95, "MaxShare": r.MaxShare, "Entropy": r.Entropy, "coverage": cov, "eta": eta})
    df = pd.DataFrame(rows)
    df.to_csv(out_tables / "monte_carlo_policy_results.csv", index=False)
    agg = df.groupby("Policy").agg(
        Mean_mean=("Mean", "mean"), Mean_sd_across_seeds=("Mean", "std"),
        SD_mean=("SD", "mean"), CVaR95_mean=("CVaR95", "mean"),
        MaxShare_mean=("MaxShare", "mean"), coverage_mean=("coverage", "mean")
    ).reset_index().sort_values("Mean_mean")
    agg.to_csv(out_tables / "monte_carlo_policy_summary.csv", index=False)

    # Paired inference on seed-level metrics against ConformalDiag and ResidualMV.
    infer = []
    for bench in ["ConformalDiag", "ResidualMV", "GraphMean"]:
        b = df[df.Policy == bench].set_index("seed")
        g = df[df.Policy == "SC-PSD"].set_index("seed")
        common = sorted(set(b.index) & set(g.index))
        for metric in ["Mean", "SD", "CVaR95", "MaxShare"]:
            d = g.loc[common, metric].to_numpy() - b.loc[common, metric].to_numpy()
            t = stats.ttest_rel(g.loc[common, metric], b.loc[common, metric])
            try:
                w = stats.wilcoxon(d, alternative="two-sided", zero_method="wilcox")
                wp = float(w.pvalue)
            except ValueError:
                wp = 1.0
            infer.append({
                "Metric": metric, "Benchmark": bench, "NSeeds": len(common),
                "GC_minus_Benchmark_mean": float(d.mean()),
                "CI95_low": float(d.mean() - stats.t.ppf(0.975, len(d)-1) * stats.sem(d)),
                "CI95_high": float(d.mean() + stats.t.ppf(0.975, len(d)-1) * stats.sem(d)),
                "paired_t_p": float(t.pvalue), "wilcoxon_p": wp,
                "fraction_GC_lower": float(np.mean(d < 0)),
            })
    infdf = pd.DataFrame(infer)
    infdf.to_csv(out_tables / "monte_carlo_paired_inference.csv", index=False)

    return agg, infdf


def score_quantile(scores: np.ndarray, alpha: float) -> float:
    scores = np.asarray(scores, float)
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie in (0, 1)")
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return float(np.inf if k == n + 1 else np.sort(scores)[k - 1])


def adaptive_half_widths(
    y: np.ndarray,
    pred: np.ndarray,
    scale: np.ndarray,
    initial_scores: np.ndarray,
    *,
    alpha_target: float = 0.10,
    gamma: float = 0.01,
    window: int = 500,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute online adaptive conformal widths without using future outcomes.

    This is a robustness extension inspired by adaptive conformal inference. It is not used
    in the baseline theorem and should not be described as inheriting split-conformal exchangeable coverage.
    """
    scores = list(np.asarray(initial_scores, float)[-window:])
    alpha_t = float(alpha_target)
    half = np.empty_like(y)
    alpha_path = np.empty(len(y))
    for t in range(len(y)):
        q = score_quantile(np.asarray(scores), alpha_t)
        half[t] = q * scale[t]
        hit = bool(np.all(np.abs(y[t] - pred[t]) <= half[t]))
        miss = 0.0 if hit else 1.0
        alpha_t = float(np.clip(alpha_t + gamma * (alpha_target - miss), 0.005, 0.40))
        current_score = float(np.max(np.abs(y[t] - pred[t]) / np.maximum(scale[t], 1e-12)))
        scores.append(current_score)
        if len(scores) > window:
            scores.pop(0)
        alpha_path[t] = alpha_t
    return half, alpha_path


def stress_tests(out_tables: Path, out_figs: Path) -> pd.DataFrame:
    train_ds = simulate_market(SimulationConfig(n_steps=3600, seed=20260901))
    X0, Y0 = train_ds["features"], train_ds["cost"]
    sl = slices(3600)
    model = GraphDiffusionRegressor(alpha=8.0).fit(X0[sl["train"]], Y0[sl["train"]])
    A0 = build_adjacencies(X0)
    scale0 = uncertainty_scale(X0, A0)
    pred0 = model.predict(X0)
    cal_scores = np.max(np.abs(Y0[sl["cal"]] - pred0[sl["cal"]]) / np.maximum(scale0[sl["cal"]], 1e-12), axis=1)
    conf = SimultaneousConformal(alpha=0.10).fit(Y0[sl["cal"]], pred0[sl["cal"]], scale0[sl["cal"]])
    Sigma = residual_covariance(Y0[sl["cal"]] - pred0[sl["cal"]])
    eta, _ = tune_eta(Y0[sl["val"]], pred0[sl["val"]], train_ds["capacity"][sl["val"]], train_ds["impact_diag"][sl["val"]], Sigma)

    scenarios = {
        "same_dgp": SimulationConfig(n_steps=900, seed=3201),
        "high_noise": SimulationConfig(n_steps=900, seed=3203, noise_multiplier=1.55),
        "stress_dominant": SimulationConfig(n_steps=900, seed=3209, calm_persist=0.92, stress_persist=0.985),
        "cost_level_shift": SimulationConfig(n_steps=900, seed=3217, cost_level_shift=0.18),
        "weak_relational": SimulationConfig(n_steps=900, seed=3221, neighbor_strength=0.0, correlation_weight=0.10),
        "strong_relational": SimulationConfig(n_steps=900, seed=3229, neighbor_strength=0.35, correlation_weight=0.78),
    }
    rows = []
    for name, cfg in scenarios.items():
        ds = simulate_market(cfg)
        X, Y = ds["features"], ds["cost"]
        pred = model.predict(X)
        A = build_adjacencies(X)
        scale = uncertainty_scale(X, A)
        fixed_half = conf.half_width(scale)
        adapt_half, alpha_path = adaptive_half_widths(Y, pred, scale, cal_scores, alpha_target=0.10, gamma=0.01, window=500)
        for mode, half in [("FixedSplit", fixed_half), ("AdaptiveOnline", adapt_half)]:
            cov = float(np.mean(np.all(np.abs(Y-pred) <= half, axis=1)))
            costs, alloc = run_policy_set(X, Y, pred, half, ds["capacity"], ds["impact_diag"], lam=0.20, kappa=0.40, Sigma=Sigma, eta=eta)
            sm = summarize_costs(costs, alloc).set_index("Policy")
            for pol in ["GraphMean", "ConformalDiag", "ResidualMV", "SC-PSD"]:
                rows.append({
                    "Scenario": name, "Calibration": mode, "Policy": pol, "Coverage": cov,
                    "Mean": float(sm.loc[pol, "Mean"]), "SD": float(sm.loc[pol, "SD"]),
                    "CVaR95": float(sm.loc[pol, "CVaR95"]), "MaxShare": float(sm.loc[pol, "MaxShare"]),
                    "MeanHalfWidth": float(np.mean(half)),
                    "FinalAdaptiveAlpha": float(alpha_path[-1]) if mode == "AdaptiveOnline" else np.nan,
                })
    df = pd.DataFrame(rows)
    df.to_csv(out_tables / "distribution_shift_stress_tests.csv", index=False)
    return df



def graph_signal_identification(out_tables: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compare the dynamic graph construction with non-topological risk regularization.

    Three data-generating regimes vary relational strength.  Within each regime we compare
    the dynamic SC-PSD matrix with (i) one static training-average graph, (ii) a node-permuted
    version of each dynamic graph, and (iii) diagonal conformal routing with no graph penalty.
    The test is falsification-oriented: if the three graph variants are nearly
    indistinguishable, the empirical evidence supports regularization but not topology-specific
    identification.
    """
    scenarios = {
        "weak": dict(neighbor_strength=0.00, correlation_weight=0.10),
        "baseline": dict(neighbor_strength=0.16, correlation_weight=0.42),
        "strong": dict(neighbor_strength=0.35, correlation_weight=0.78),
    }
    seeds = [101, 307, 503, 701, 1009]
    rows: list[dict[str, float | int | str]] = []

    for scenario, kwargs in scenarios.items():
        for seed in seeds:
            ds = simulate_market(SimulationConfig(n_steps=1500, seed=seed, **kwargs))
            X, Y = ds["features"], ds["cost"]
            sl = slices(len(X))
            model = GraphDiffusionRegressor(alpha=8.0).fit(X[sl["train"]], Y[sl["train"]])
            pred = model.predict(X)
            A = build_adjacencies(X)
            scale = uncertainty_scale(X, A)
            conf = SimultaneousConformal(alpha=0.10).fit(
                Y[sl["cal"]], pred[sl["cal"]], scale[sl["cal"]]
            )
            half = conf.half_width(scale)

            # One graph estimated from training information only.
            A_static = normalize_adjacency(np.mean(A[sl["train"]], axis=0))
            # Fixed node relabeling for each replication.  The permutation is chosen without
            # reference to test outcomes and applied to every test-time adjacency matrix.
            rng = np.random.default_rng(seed + 99173)
            perm = rng.permutation(X.shape[1])

            policy_costs = {n: [] for n in ["SC-PSD", "StaticGraph", "PermutedGraph", "ConformalDiag"]}
            policy_alloc = {n: [] for n in policy_costs}
            for t in range(sl["test"].start, sl["test"].stop):
                H = np.diag(ds["impact_diag"][t])
                cap = ds["capacity"][t]
                base = pred[t] + half[t]
                A_dyn = A[t]
                A_perm = A_dyn[np.ix_(perm, perm)]
                Q_dyn = graph_uncertainty_matrix(half[t], A_dyn, 0.40)
                Q_static = graph_uncertainty_matrix(half[t], A_static, 0.40)
                Q_perm = graph_uncertainty_matrix(half[t], A_perm, 0.40)
                allocations = {
                    "SC-PSD": solve_box_qp(base, H + 0.40 * Q_dyn, cap),
                    "StaticGraph": solve_box_qp(base, H + 0.40 * Q_static, cap),
                    "PermutedGraph": solve_box_qp(base, H + 0.40 * Q_perm, cap),
                    "ConformalDiag": solve_box_qp(base, H, cap),
                }
                for name, u in allocations.items():
                    policy_alloc[name].append(u)
                    policy_costs[name].append(realized_cost(Y[t], ds["impact_diag"][t], u))

            alloc_np = {k: np.asarray(v) for k, v in policy_alloc.items()}
            costs_np = {k: np.asarray(v) for k, v in policy_costs.items()}
            sm = summarize_costs(costs_np, alloc_np)
            for _, r in sm.iterrows():
                rows.append({
                    "Scenario": scenario, "seed": seed, "Policy": r.Policy,
                    "Mean": r.Mean, "SD": r.SD, "CVaR95": r.CVaR95,
                    "MaxShare": r.MaxShare,
                })

    raw = pd.DataFrame(rows)
    raw.to_csv(out_tables / "graph_signal_identification.csv", index=False)
    summary = raw.groupby(["Scenario", "Policy"], as_index=False).agg(
        Mean=("Mean", "mean"), SD=("SD", "mean"),
        CVaR95=("CVaR95", "mean"), MaxShare=("MaxShare", "mean")
    )
    summary.to_csv(out_tables / "graph_signal_identification_summary.csv", index=False)

    paired_rows = []
    for scenario in scenarios:
        sub = raw[raw.Scenario == scenario]
        gc = sub[sub.Policy == "SC-PSD"].set_index("seed")
        for benchmark in ["StaticGraph", "PermutedGraph", "ConformalDiag"]:
            b = sub[sub.Policy == benchmark].set_index("seed")
            common = sorted(set(gc.index) & set(b.index))
            for metric in ["Mean", "SD", "CVaR95", "MaxShare"]:
                d = gc.loc[common, metric].to_numpy() - b.loc[common, metric].to_numpy()
                paired_rows.append({
                    "Scenario": scenario, "Benchmark": benchmark, "Metric": metric,
                    "GC_minus_Benchmark_mean": float(np.mean(d)),
                    "fraction_GC_lower": float(np.mean(d < 0)),
                })
    paired = pd.DataFrame(paired_rows)
    paired.to_csv(out_tables / "graph_signal_paired_differences.csv", index=False)
    return raw, summary, paired

def scalability(out_tables: Path, out_figs: Path) -> pd.DataFrame:
    rows = []
    for m in [4, 8, 16, 32]:
        ds = simulate_market(SimulationConfig(n_steps=600, n_venues=m, seed=7000+m))
        X, Y = ds["features"], ds["cost"]
        sl = slices(600)
        t0 = time.perf_counter()
        model = GraphDiffusionRegressor(alpha=8.0).fit(X[sl["train"]], Y[sl["train"]])
        fit_sec = time.perf_counter()-t0
        pred = model.predict(X)
        A = build_adjacencies(X)
        scale = uncertainty_scale(X, A)
        conf = SimultaneousConformal(alpha=0.10).fit(Y[sl["cal"]], pred[sl["cal"]], scale[sl["cal"]])
        half = conf.half_width(scale)
        times = []
        failures = 0
        quantity_err = []
        test_idx = list(range(sl["test"].start, sl["test"].stop))[:50]
        for t in test_idx:
            H = np.diag(ds["impact_diag"][t])
            Q = graph_uncertainty_matrix(half[t], A[t], 0.40)
            st = time.perf_counter()
            try:
                u = solve_box_qp(pred[t] + half[t], H + 0.40 * Q, ds["capacity"][t])
                quantity_err.append(abs(float(u.sum())-1.0))
            except Exception:
                failures += 1
            times.append((time.perf_counter()-st) * 1000.0)
        rows.append({
            "Venues": m, "FitSeconds": fit_sec, "MeanRouteMilliseconds": float(np.mean(times)),
            "P95RouteMilliseconds": float(np.quantile(times, 0.95)), "Failures": failures,
            "MaxQuantityError": float(max(quantity_err) if quantity_err else np.nan),
        })
    df = pd.DataFrame(rows)
    df.to_csv(out_tables / "scalability_profile.csv", index=False)
    return df


def write_summary(out_tables: Path, components: dict) -> None:
    def rec(obj):
        if isinstance(obj, pd.DataFrame):
            return obj.to_dict(orient="records")
        if isinstance(obj, (np.floating, np.integer)):
            return obj.item()
        if isinstance(obj, dict):
            return {k: rec(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [rec(v) for v in obj]
        return obj
    (out_tables / "empirical_validation_summary.json").write_text(json.dumps(rec(components), indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-count", type=int, default=20, help="Monte Carlo seeds for routing robustness")
    ap.add_argument("--mc-steps", type=int, default=1800)
    ap.add_argument("--out", default=str(ROOT / "results" / "empirical_validation"))
    ap.add_argument("--data-out", default=str(ROOT / "data" / "empirical_validation"))
    args = ap.parse_args()

    out = Path(args.out); tables = out / "tables"; figs = out / "figures"; data_out = Path(args.data_out)
    tables.mkdir(parents=True, exist_ok=True); figs.mkdir(parents=True, exist_ok=True); data_out.mkdir(parents=True, exist_ok=True)

    print("[1/7] predictive ablation")
    base_ds = simulate_market(SimulationConfig(n_steps=3600, seed=20260901))
    pred_ab = predictive_ablation(base_ds, tables)

    print("[2/7] expanded primary benchmark")
    primary, primary_diag = benchmark_primary(tables, data_out)

    print("[3/7] proposition-level numerical diagnostics")
    prop = proposition_diagnostics(tables, figs)

    print("[4/7] multi-seed routing robustness")
    seed_pool = [11, 23, 47, 71, 101, 149, 211, 307, 401, 503, 601, 701, 809, 907, 1009, 1201, 1409, 1601, 1801, 2026, 3203, 4409, 5501, 6607, 7703, 8803, 9901, 12011, 15013, 20260901]
    seeds = seed_pool[: max(3, min(args.seed_count, len(seed_pool)))]
    mc_agg, mc_inf = multi_seed_routing(tables, figs, seeds=seeds, steps=args.mc_steps)

    print("[5/7] distribution-shift and adaptive-calibration stress tests")
    stress = stress_tests(tables, figs)

    print("[6/7] graph-signal identification and falsification")
    graph_raw, graph_summary, graph_paired = graph_signal_identification(tables)

    print("[7/7] scalability")
    scale = scalability(tables, figs)

    meta = {
        "generated_at": "2026-09-02",
        "evidentiary_status": "controlled synthetic mechanism study; not exchange evidence",
        "monte_carlo_seed_count": len(seeds),
        "monte_carlo_steps": args.mc_steps,
        "base_simulation": asdict(SimulationConfig(n_steps=3600, seed=20260901)),
        "primary_diagnostics": primary_diag,
        "proposition_diagnostics": prop,
        "graph_signal_scenarios": ["weak", "baseline", "strong"],
        "graph_signal_seed_count": 5,
    }
    (tables / "validation_metadata.json").write_text(json.dumps(meta, indent=2))
    write_summary(tables, {"predictive": pred_ab, "primary": primary, "mc_summary": mc_agg, "mc_inference": mc_inf, "stress": stress, "graph_signal_identification": graph_summary, "graph_signal_paired": graph_paired, "scalability": scale, "metadata": meta})

    sys.path.insert(0, str(ROOT / "visualization"))
    from publication import (configure_publication_graphics, figure_coverage_calibration, figure_monte_carlo_tradeoff,
                             figure_distribution_shift, figure_graph_falsification, figure_scalability)
    configure_publication_graphics()
    figure_coverage_calibration(ROOT); figure_monte_carlo_tradeoff(ROOT); figure_distribution_shift(ROOT)
    figure_graph_falsification(ROOT); figure_scalability(ROOT)

    print("\nValidation completed. Key tables:")
    print(primary.to_string(index=False))
    print("\nMonte Carlo summary:")
    print(mc_agg.to_string(index=False))
    print("\nProposition diagnostics:")
    print(json.dumps(prop, indent=2))


if __name__ == "__main__":
    main()
