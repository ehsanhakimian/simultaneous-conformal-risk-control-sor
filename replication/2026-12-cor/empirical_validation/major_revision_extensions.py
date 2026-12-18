"""Major-revision empirical extensions for the SC-PSD routing paper.

The module keeps three distinct sources of evidence separate:

1. an external NASDAQ-ITCH parameter-transfer proxy based on the published
   lit-pool estimates in Ji, Xu and Zhu (2026).  The raw ITCH feed is not
   redistributed or re-estimated here, so the output is explicitly labelled
   as an external market-data proxy validation rather than a new raw-feed
   backtest;
2. a factorial repeated-seed study with paired confidence intervals for the
   economic effects of PSD regularization over alpha, lambda, venue count and
   PSD specification;
3. compact helpers used by the manuscript's execution-proxy decision-regret
   diagnostic.

The script never fabricates proprietary market observations.  Market-derived
parameters and simulator-derived outcomes are stored in separate tables with
explicit provenance fields.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "code"))

from gcsor.backtest import build_adjacencies  # noqa: E402
from gcsor.conformal import SimultaneousConformal, uncertainty_scale  # noqa: E402
from gcsor.data import SimulationConfig, simulate_market  # noqa: E402
from gcsor.graph import graph_uncertainty_matrix  # noqa: E402
from gcsor.model import GraphDiffusionRegressor  # noqa: E402
from gcsor.router import solve_box_qp  # noqa: E402


JXZ_PARAMETERS = pd.DataFrame(
    [
        {"venue": "PSX", "p": -1.1439, "p2": 0.0008, "sigma2": -0.031, "sigma2_2": 0.0391},
        {"venue": "BX", "p": -1.4709, "p2": -0.000001, "sigma2": -0.000001, "sigma2_2": 0.000001},
        {"venue": "NASDAQ", "p": -0.07, "p2": -0.0002, "sigma2": -0.000004, "sigma2_2": 0.00056},
    ]
)


def _split(n: int) -> dict[str, slice]:
    a, b, c = int(0.50 * n), int(0.70 * n), int(0.85 * n)
    return {"train": slice(0, a), "cal": slice(a, b), "val": slice(b, c), "test": slice(c, n)}


def _realized_cost(y: np.ndarray, impact: np.ndarray, u: np.ndarray) -> float:
    return float(y @ u + 0.5 * np.sum(impact * u * u))


def _cvar(z: np.ndarray, level: float = 0.95) -> float:
    z = np.asarray(z, dtype=float)
    threshold = np.quantile(z, level)
    tail = z[z >= threshold]
    return float(tail.mean())


def _metrics(costs: np.ndarray, allocations: np.ndarray) -> dict[str, float]:
    costs = np.asarray(costs, dtype=float)
    allocations = np.asarray(allocations, dtype=float)
    return {
        "MeanCost": float(costs.mean()),
        "DispersionSD": float(costs.std(ddof=1)),
        "TailCostCVaR95": _cvar(costs, 0.95),
        "MaxVenueShare": float(np.max(allocations, axis=1).mean()),
    }


def _residual_correlation(residuals: np.ndarray) -> np.ndarray:
    residuals = np.asarray(residuals, dtype=float)
    cov = np.cov(residuals.T, ddof=1)
    if np.ndim(cov) == 0:
        cov = np.array([[float(cov)]])
    sd = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    corr = cov / np.outer(sd, sd)
    corr = 0.5 * (corr + corr.T)
    # Project to the PSD cone because finite samples can produce tiny negative
    # eigenvalues after numerical standardization.
    vals, vecs = np.linalg.eigh(corr)
    corr = (vecs * np.maximum(vals, 1e-8)) @ vecs.T
    d = np.sqrt(np.maximum(np.diag(corr), 1e-12))
    corr = corr / np.outer(d, d)
    return 0.5 * (corr + corr.T)


def _psd_matrix(
    spec: str,
    half_width: np.ndarray,
    dynamic_A: np.ndarray,
    residual_corr: np.ndarray,
    permutation: np.ndarray,
    kappa: float = 0.40,
) -> np.ndarray:
    r = np.asarray(half_width, dtype=float)
    rbar = max(float(r.mean()), 1e-12)
    W = np.diag(r / rbar)
    if spec == "Diagonal":
        Q = W @ W
    elif spec == "ResidualCov":
        Q = W @ residual_corr @ W
    elif spec == "DynamicGraph":
        Q = graph_uncertainty_matrix(r, dynamic_A, kappa)
    elif spec == "PermutedGraph":
        A = dynamic_A[np.ix_(permutation, permutation)]
        Q = graph_uncertainty_matrix(r, A, kappa)
    else:
        raise ValueError(f"unknown PSD specification: {spec}")
    return 0.5 * (Q + Q.T)


def _paired_ci(values: np.ndarray, confidence: float = 0.95) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    estimate = float(values.mean())
    if len(values) < 2 or float(values.std(ddof=1)) <= 1e-15:
        return estimate, estimate, estimate
    se = float(stats.sem(values))
    crit = float(stats.t.ppf((1.0 + confidence) / 2.0, df=len(values) - 1))
    return estimate, estimate - crit * se, estimate + crit * se


def external_itch_parameter_transfer(out_tables: Path, out_data: Path) -> dict[str, pd.DataFrame]:
    """Evaluate the published Ji-Xu-Zhu lit-pool surfaces without refitting them.

    Ji, Xu and Zhu estimate these coefficients from synchronized NASDAQ BX,
    NASDAQ PSX and Nasdaq Stock Market order-book snapshots on 27 March 2019,
    11:00--13:00, using 60 two-minute buckets.  Their dark-pool coefficients are
    synthetic and are intentionally excluded here.
    """
    source = JXZ_PARAMETERS.copy()
    source["source"] = "Ji, Xu and Zhu (2026), Online Companion Table EC.1"
    source["source_market"] = "NASDAQ BX / NASDAQ PSX / Nasdaq Stock Market"
    source["source_date"] = "2019-03-27"
    source["source_window"] = "11:00-13:00"
    source["raw_feed_reestimated_in_this_package"] = False
    source.to_csv(out_data / "jxz_itch_lit_pool_parameters.csv", index=False)

    curves = []
    for row in JXZ_PARAMETERS.itertuples(index=False):
        for q in range(1, 11):
            mean_pnl = row.p * q + row.p2 * q * q
            variance = row.sigma2 * q + row.sigma2_2 * q * q
            curves.append(
                {
                    "Venue": row.venue,
                    "Quantity": q,
                    "PublishedMeanPnLProxy": float(mean_pnl),
                    "PublishedMeanCostProxy": float(-mean_pnl),
                    "PublishedVarianceProxy": float(variance),
                }
            )
    curves_df = pd.DataFrame(curves)
    curves_df.to_csv(out_tables / "external_itch_parameter_transfer_curves.csv", index=False)

    # Reconstruct a finite three-lit-pool allocation problem from the published
    # surfaces.  The calculation transfers reported parameters; it neither
    # implements RISE/RISE++ nor represents a live execution backtest.
    actions = []
    S = 10
    for q_psx in range(S + 1):
        for q_bx in range(S - q_psx + 1):
            q_nas = S - q_psx - q_bx
            q = np.array([q_psx, q_bx, q_nas], dtype=float)
            p = JXZ_PARAMETERS["p"].to_numpy(float)
            p2 = JXZ_PARAMETERS["p2"].to_numpy(float)
            s1 = JXZ_PARAMETERS["sigma2"].to_numpy(float)
            s2 = JXZ_PARAMETERS["sigma2_2"].to_numpy(float)
            mean_pnl = float(np.sum(p * q + p2 * q * q))
            variance = float(np.sum(s1 * q + s2 * q * q))
            actions.append(
                {
                    "PSX": int(q_psx),
                    "BX": int(q_bx),
                    "NASDAQ": int(q_nas),
                    "MeanPnLProxy": mean_pnl,
                    "MeanCostProxy": -mean_pnl,
                    "VarianceProxy": variance,
                }
            )
    action_df = pd.DataFrame(actions)
    action_df.to_csv(out_tables / "external_itch_three_lit_action_surface.csv", index=False)

    selected = []
    for rho in [0.0, 0.5, 1.0, 2.0]:
        # Match Ji-Xu-Zhu's sign convention: minimize variance - rho * mean reward.
        objective = action_df["VarianceProxy"] - rho * action_df["MeanPnLProxy"]
        j = int(objective.idxmin())
        r = action_df.loc[j]
        selected.append(
            {
                "RiskToleranceRho": rho,
                "PSX": int(r.PSX),
                "BX": int(r.BX),
                "NASDAQ": int(r.NASDAQ),
                "MeanCostProxy": float(r.MeanCostProxy),
                "VarianceProxy": float(r.VarianceProxy),
                "MVObjective": float(objective.loc[j]),
            }
        )
    selected_df = pd.DataFrame(selected)
    selected_df.to_csv(out_tables / "external_itch_three_lit_mv_transfer.csv", index=False)

    provenance = {
        "status": "external published-parameter market-data proxy validation",
        "raw_itch_reestimated_here": False,
        "live_multi_venue_execution_backtest": False,
        "source": "Ji, Xu and Zhu (2026), Risk-Aware Linear Bandits: Theory and Applications in Smart Order Routing",
        "source_details": "Published lit-pool coefficients estimated from synchronized BX, PSX and NASDAQ order-book snapshots on 2019-03-27, 11:00-13:00; 60 two-minute buckets. Dark-pool parameters from that paper are excluded because they were generated synthetically.",
        "parent_quantity": S,
        "action_count": len(action_df),
    }
    (out_tables / "external_itch_proxy_provenance.json").write_text(json.dumps(provenance, indent=2))
    return {"curves": curves_df, "actions": action_df, "selected": selected_df}


def effect_size_grid(
    out_tables: Path,
    *,
    seeds: list[int],
    steps: int = 1200,
    test_points: int = 60,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run a factorial paired-effect study relative to ConformalDiag.

    The economic effect is defined as policy minus ConformalDiag for the same
    seed, alpha and venue count.  Thus negative differences in cost, dispersion,
    tail cost and maximum share all favor the PSD policy, except that a positive
    mean-cost difference is an interpretable robustness premium rather than an
    estimation failure.
    """
    alphas = [0.05, 0.10, 0.20]
    lambdas = [0.10, 0.20, 0.80]
    venue_counts = [4, 8, 12]
    specs = ["Diagonal", "ResidualCov", "DynamicGraph", "PermutedGraph"]

    rows: list[dict[str, float | int | str]] = []
    for m in venue_counts:
        for seed in seeds:
            ds = simulate_market(SimulationConfig(n_steps=steps, n_venues=m, seed=seed))
            X, Y = ds["features"], ds["cost"]
            sl = _split(steps)
            model = GraphDiffusionRegressor(alpha=8.0).fit(X[sl["train"]], Y[sl["train"]])
            pred = model.predict(X)
            adj = build_adjacencies(X)
            scale = uncertainty_scale(X, adj)
            residual_corr = _residual_correlation(Y[sl["cal"]] - pred[sl["cal"]])
            rng = np.random.default_rng(890123 + 31 * seed + m)
            perm = rng.permutation(m)

            full_test = np.arange(sl["test"].start, sl["test"].stop)
            if len(full_test) > test_points:
                idx = np.unique(np.linspace(full_test[0], full_test[-1], test_points).round().astype(int))
            else:
                idx = full_test

            for alpha in alphas:
                conf = SimultaneousConformal(alpha=alpha).fit(
                    Y[sl["cal"]], pred[sl["cal"]], scale[sl["cal"]]
                )
                half = conf.half_width(scale)

                baseline_costs, baseline_alloc = [], []
                for t in idx:
                    H = np.diag(ds["impact_diag"][t])
                    u = solve_box_qp(pred[t] + half[t], H, ds["capacity"][t])
                    baseline_alloc.append(u)
                    baseline_costs.append(_realized_cost(Y[t], ds["impact_diag"][t], u))
                base_metrics = _metrics(np.asarray(baseline_costs), np.asarray(baseline_alloc))
                rows.append(
                    {
                        "Seed": seed,
                        "Alpha": alpha,
                        "Lambda": 0.0,
                        "VenueCount": m,
                        "PSDSpec": "None",
                        "Policy": "ConformalDiag",
                        **base_metrics,
                    }
                )

                for lam, spec in itertools.product(lambdas, specs):
                    policy_costs, policy_alloc = [], []
                    for t in idx:
                        H = np.diag(ds["impact_diag"][t])
                        Q = _psd_matrix(spec, half[t], adj[t], residual_corr, perm)
                        u = solve_box_qp(
                            pred[t] + half[t], H + 2.0 * lam * Q, ds["capacity"][t]
                        )
                        policy_alloc.append(u)
                        policy_costs.append(_realized_cost(Y[t], ds["impact_diag"][t], u))
                    rows.append(
                        {
                            "Seed": seed,
                            "Alpha": alpha,
                            "Lambda": lam,
                            "VenueCount": m,
                            "PSDSpec": spec,
                            "Policy": "SC-PSD",
                            **_metrics(np.asarray(policy_costs), np.asarray(policy_alloc)),
                        }
                    )

    raw = pd.DataFrame(rows)
    raw.to_csv(out_tables / "effect_size_grid_seed_level.csv", index=False)

    effect_rows: list[dict[str, float | int | str | bool]] = []
    metric_names = ["MeanCost", "DispersionSD", "TailCostCVaR95", "MaxVenueShare"]
    for (alpha, lam, m, spec), sub in raw[raw.Policy == "SC-PSD"].groupby(
        ["Alpha", "Lambda", "VenueCount", "PSDSpec"], sort=True
    ):
        baseline = raw[
            (raw.Policy == "ConformalDiag")
            & (raw.Alpha == alpha)
            & (raw.VenueCount == m)
        ].set_index("Seed")
        policy = sub.set_index("Seed")
        common = sorted(set(baseline.index) & set(policy.index))
        for metric in metric_names:
            d = policy.loc[common, metric].to_numpy(float) - baseline.loc[common, metric].to_numpy(float)
            est, lo, hi = _paired_ci(d)
            effect_rows.append(
                {
                    "Alpha": alpha,
                    "Lambda": lam,
                    "VenueCount": m,
                    "PSDSpec": spec,
                    "Metric": metric,
                    "NSeeds": len(common),
                    "Effect_PSD_minus_ConformalDiag": est,
                    "CI95_Lower": lo,
                    "CI95_Upper": hi,
                    "CI_excludes_zero": bool(lo > 0 or hi < 0),
                    "Fraction_PSD_lower": float(np.mean(d < 0)),
                }
            )
    effects = pd.DataFrame(effect_rows)
    effects.to_csv(out_tables / "effect_size_grid_paired_ci.csv", index=False)

    # Store a compact summary for manuscript tables and regression checks.
    summary = (
        effects.groupby(["Metric", "PSDSpec"], as_index=False)
        .agg(
            MedianEffect=("Effect_PSD_minus_ConformalDiag", "median"),
            FractionNegative=("Effect_PSD_minus_ConformalDiag", lambda x: float(np.mean(np.asarray(x) < 0))),
            FractionCIExcludesZero=("CI_excludes_zero", "mean"),
        )
    )
    summary.to_csv(out_tables / "effect_size_grid_summary.csv", index=False)
    return raw, effects


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results" / "empirical_validation"))
    ap.add_argument("--data-out", default=str(ROOT / "data" / "external_market_proxy"))
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--test-points", type=int, default=60)
    ap.add_argument("--seed-count", type=int, default=6)
    args = ap.parse_args()

    out = Path(args.out)
    tables = out / "tables"
    data_out = Path(args.data_out)
    tables.mkdir(parents=True, exist_ok=True)
    data_out.mkdir(parents=True, exist_ok=True)

    print("[1/2] external NASDAQ-ITCH published-parameter transfer")
    ext = external_itch_parameter_transfer(tables, data_out)
    print(ext["selected"].to_string(index=False))

    seed_pool = [101, 211, 307, 503, 701, 1009, 1409, 1801, 2026, 3203]
    seeds = seed_pool[: max(3, min(args.seed_count, len(seed_pool)))]
    print(f"[2/2] factorial paired-effect grid using {len(seeds)} seeds")
    _, effects = effect_size_grid(
        tables, seeds=seeds, steps=args.steps, test_points=args.test_points
    )
    print(effects.head(12).to_string(index=False))

    metadata = {
        "generated_at": "2026-09-08",
        "effect_grid_seeds": seeds,
        "effect_grid_steps": args.steps,
        "effect_grid_test_points_per_seed_alpha": args.test_points,
        "effect_grid_alpha": [0.05, 0.10, 0.20],
        "effect_grid_lambda": [0.10, 0.20, 0.80],
        "effect_grid_venue_count": [4, 8, 12],
        "effect_grid_psd_specs": ["Diagonal", "ResidualCov", "DynamicGraph", "PermutedGraph"],
        "external_market_status": "published NASDAQ-ITCH parameter-transfer proxy; not a new raw-feed or live-routing backtest",
    }
    (tables / "major_revision_extensions_metadata.json").write_text(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
