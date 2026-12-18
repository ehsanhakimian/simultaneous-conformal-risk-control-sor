"""Figure-generation routines for the SC-PSD manuscript and archive.

Figure rules
-----------------
1. Each figure answers one empirical question; avoid decorative charts.
2. Prefer paired differences, uncertainty intervals, and reference lines to raw bars.
3. Encode identity redundantly with marker/linestyle as well as the default color cycle.
4. Use vector PDF for manuscript insertion and 600-dpi PNG for the backup picture folder.
5. Keep typography, line weight, margins, and panel labeling consistent across the paper.
6. Never alter numerical results: every plot is generated from the archived CSV outputs.
"""

from __future__ import annotations
from pathlib import Path
import shutil
import math
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
from scipy import stats

POLICY_ORDER = ["SC-PSD", "ConformalDiag", "ResidualMV", "GraphMean", "Greedy", "Equal"]
POLICY_MARKER = {
    "SC-PSD": "o",
    "ConformalDiag": "s",
    "ResidualMV": "^",
    "GraphMean": "D",
    "Greedy": "v",
    "Equal": "P",
}
POLICY_LINE = {
    "SC-PSD": "-",
    "ConformalDiag": "--",
    "ResidualMV": "-.",
    "GraphMean": ":",
    "Greedy": (0, (5, 2)),
    "Equal": (0, (1, 1)),
}


def configure_publication_graphics() -> None:
    """Set consistent manuscript typography and line weights without fixing a color palette."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8.5,
        "axes.labelsize": 9.0,
        "axes.titlesize": 9.0,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.5,
        "axes.linewidth": 0.7,
        "lines.linewidth": 1.35,
        "lines.markersize": 5.0,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "figure.dpi": 120,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "mathtext.fontset": "stix",
    })


def clean_axis(ax: plt.Axes, grid_axis: str | None = None) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, alpha=0.17, linewidth=0.55)
        ax.set_axisbelow(True)


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(-0.12, 1.04, label, transform=ax.transAxes, fontweight="bold",
            fontsize=9.5, va="bottom", ha="left")


def _safe_ci(x: pd.Series | np.ndarray, level: float = 0.95) -> tuple[float, float, float]:
    a = np.asarray(pd.Series(x).dropna(), dtype=float)
    m = float(np.mean(a))
    if len(a) < 2:
        return m, m, m
    se = float(stats.sem(a))
    q = float(stats.t.ppf(0.5 + level / 2, len(a) - 1))
    return m, m - q * se, m + q * se


def _save(fig: plt.Figure, stem: str, figure_dir: Path, picture_dir: Path) -> None:
    figure_dir.mkdir(parents=True, exist_ok=True)
    picture_dir.mkdir(parents=True, exist_ok=True)
    pdf = figure_dir / f"{stem}.pdf"
    eps = figure_dir / f"{stem}.eps"
    png = figure_dir / f"{stem}.png"
    fig.savefig(pdf)
    fig.savefig(eps, format="eps")
    fig.savefig(png, dpi=600)
    shutil.copy2(png, picture_dir / f"{stem}.png")
    plt.close(fig)


def figure_coverage_calibration(root: Path) -> None:
    tables = root / "results" / "empirical_validation" / "tables"
    by_seed = pd.read_csv(tables / "prop1_coverage_by_seed.csv")
    summary = pd.read_csv(tables / "prop1_coverage_summary.csv")
    fig, ax = plt.subplots(figsize=(5.5, 4.15), constrained_layout=True)
    rng = np.random.default_rng(20260902)
    for nominal in sorted(by_seed["nominal_coverage"].unique()):
        g = by_seed[np.isclose(by_seed["nominal_coverage"], nominal)]
        jitter = rng.normal(0.0, 0.0036, len(g))
        ax.scatter(np.full(len(g), nominal) + jitter, g["coverage"], s=13, alpha=0.33, linewidths=0.25)
    s = summary.sort_values("nominal_coverage")
    means, lows, highs = [], [], []
    for nominal in s["nominal_coverage"]:
        vals = by_seed[np.isclose(by_seed["nominal_coverage"], nominal)]["coverage"]
        m, lo, hi = _safe_ci(vals)
        means.append(m); lows.append(lo); highs.append(hi)
    yerr = np.vstack([np.array(means)-np.array(lows), np.array(highs)-np.array(means)])
    ax.errorbar(s["nominal_coverage"], means, yerr=yerr, fmt="o", capsize=3.2,
                elinewidth=1.1, markeredgewidth=0.8, label="Mean and 95% CI")
    lim = (0.74, 0.985)
    ax.plot(lim, lim, linestyle="--", linewidth=1.0, label="Nominal = empirical")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("Nominal simultaneous coverage"); ax.set_ylabel("Empirical simultaneous coverage")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100*v:.0f}%"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100*v:.0f}%"))
    clean_axis(ax, "both")
    ax.legend(frameon=False, loc="lower right")
    ax.text(0.03, 0.96, "15 independent seeds per nominal target", transform=ax.transAxes, fontsize=7.2, va="top")
    _save(fig, "fig01_coverage_calibration", root / "results" / "publication_figures", root / "pictures")

def figure_monte_carlo_tradeoff(root: Path) -> None:
    """Plot paired seed-level effects on scales that remain legible after typesetting."""
    raw = pd.read_csv(root / "results" / "empirical_validation" / "tables" / "monte_carlo_policy_results.csv")
    base = raw[raw.Policy == "ConformalDiag"].set_index("seed")
    policies = [p for p in ["SC-PSD", "ResidualMV", "GraphMean", "Greedy", "Equal"] if p in set(raw.Policy)]
    metrics = [
        ("Mean", r"$\Delta$ mean cost (bps)", 1.0),
        # The effects are only a few thousandths of a basis point.  Expressing
        # them in 10^{-3} bps avoids a row of overlapping four-decimal ticks.
        ("SD", r"$\Delta$ SD ($10^{-3}$ bps)", 1000.0),
        ("MaxShare", r"$\Delta$ max venue share (pp)", 100.0),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 3.55), constrained_layout=True, sharey=True)
    y = np.arange(len(policies))[::-1]
    for ax, (metric, xlabel, scale) in zip(axes, metrics):
        for yi, policy in zip(y, policies):
            g = raw[raw.Policy == policy].set_index("seed")
            common = sorted(set(base.index) & set(g.index))
            d = scale * (g.loc[common, metric] - base.loc[common, metric])
            m, lo, hi = _safe_ci(d)
            ax.errorbar(m, yi, xerr=np.array([[m-lo], [hi-m]]), fmt=POLICY_MARKER[policy],
                        capsize=2.4, elinewidth=0.9, markeredgewidth=0.7)
        ax.axvline(0, linestyle="--", linewidth=0.9)
        ax.set_xlabel(xlabel)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
        clean_axis(ax, "x")
    axes[0].set_yticks(y, policies)
    panel_label(axes[0], "(a)"); panel_label(axes[1], "(b)"); panel_label(axes[2], "(c)")
    _save(fig, "fig02_cost_risk_concentration_frontier", root / "results" / "publication_figures", root / "pictures")

def figure_distribution_shift(root: Path) -> None:
    df = pd.read_csv(root / "results" / "empirical_validation" / "tables" / "distribution_shift_stress_tests.csv")
    d = df[df.Policy == "SC-PSD"].pivot(index="Scenario", columns="Calibration", values="Coverage")
    desired = ["same_dgp", "high_noise", "stress_dominant", "cost_level_shift", "weak_relational", "strong_relational"]
    labels = {"same_dgp": "Same DGP", "high_noise": "High noise", "stress_dominant": "Stress dominant",
              "cost_level_shift": "Cost-level shift", "weak_relational": "Weak relational", "strong_relational": "Strong relational"}
    d = d.reindex([x for x in desired if x in d.index]); y = np.arange(len(d))[::-1]
    fig, ax = plt.subplots(figsize=(6.7, 4.05), constrained_layout=True)
    fixed = d["FixedSplit"].to_numpy(); adapt = d["AdaptiveOnline"].to_numpy()
    for yi, f, a in zip(y, fixed, adapt): ax.plot([f, a], [yi, yi], linewidth=1.1, alpha=0.65)
    ax.scatter(fixed, y, marker="s", s=30, label="Fixed split"); ax.scatter(adapt, y, marker="o", s=30, label="Adaptive online")
    ax.axvline(0.90, linestyle="--", linewidth=1.0, label="90% target")
    ax.set_yticks(y, [labels[i] for i in d.index]); ax.set_xlim(min(0.55, float(fixed.min())-0.02), 0.925)
    ax.set_xlabel("Simultaneous coverage"); ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100*v:.0f}%"))
    for yi, f, a in zip(y, fixed, adapt):
        ax.text(f-0.008, yi+0.15, f"{100*f:.1f}", ha="right", fontsize=6.7)
        ax.text(a+0.006, yi+0.15, f"{100*a:.1f}", ha="left", fontsize=6.7)
    clean_axis(ax, "x")
    ax.legend(frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.06), columnspacing=1.2)
    _save(fig, "fig03_distribution_shift_recovery", root / "results" / "publication_figures", root / "pictures")

def figure_graph_falsification(root: Path) -> None:
    s = pd.read_csv(root / "results" / "empirical_validation" / "tables" / "graph_signal_identification_summary.csv")
    scenarios = ["weak", "baseline", "strong"]
    benchmarks = ["PermutedGraph", "StaticGraph", "ConformalDiag"]
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.65), constrained_layout=True)

    for ax, metric, xlabel in [
        (axes[0], "Mean", "Alternative minus dynamic SC-PSD mean cost (bps)"),
        (axes[1], "MaxShare", "Alternative minus dynamic SC-PSD max share"),
    ]:
        ybase = np.arange(len(scenarios))[::-1]
        offsets = {-0.18: "PermutedGraph", 0.0: "StaticGraph", 0.18: "ConformalDiag"}
        for off, benchmark in offsets.items():
            vals=[]
            for sc in scenarios:
                gc = float(s[(s.Scenario==sc)&(s.Policy=="SC-PSD")][metric].iloc[0])
                b = float(s[(s.Scenario==sc)&(s.Policy==benchmark)][metric].iloc[0])
                vals.append(b-gc)
            ax.scatter(vals, ybase+off, marker=POLICY_MARKER.get(benchmark, "o"), s=28, label=benchmark)
            for v, yy in zip(vals, ybase+off):
                ax.plot([0, v], [yy, yy], linewidth=0.7, alpha=0.45)
        ax.axvline(0, linewidth=0.9, linestyle="--")
        ax.set_yticks(ybase, [x.capitalize() for x in scenarios])
        ax.set_xlabel(xlabel)
        clean_axis(ax, "x")
    axes[1].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100*v:+.1f} pp"))
    panel_label(axes[0], "(a)"); panel_label(axes[1], "(b)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.04))
    _save(fig, "fig04_graph_falsification", root / "results" / "publication_figures", root / "pictures")


def figure_scalability(root: Path) -> None:
    df = pd.read_csv(root / "results" / "empirical_validation" / "tables" / "scalability_profile.csv")
    fig, ax = plt.subplots(figsize=(5.7, 3.8), constrained_layout=True)
    ax.plot(df.Venues, df.MeanRouteMilliseconds, marker="o", linestyle="-", label="Mean solve time")
    ax.plot(df.Venues, df.P95RouteMilliseconds, marker="s", linestyle="--", label="95th percentile")
    ax.fill_between(df.Venues, df.MeanRouteMilliseconds, df.P95RouteMilliseconds, alpha=0.10)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(df.Venues, [str(int(v)) for v in df.Venues])
    ax.set_xlabel("Number of venues")
    ax.set_ylabel("QP solve time (ms, log scale)")
    clean_axis(ax, "both")
    ax.legend(frameon=False, loc="upper left")
    last=df.iloc[-1]
    ax.annotate(f"32 venues: {last.MeanRouteMilliseconds:.2f} ms mean\n{last.P95RouteMilliseconds:.2f} ms P95",
                (last.Venues, last.P95RouteMilliseconds), xytext=(-90,-4), textcoords="offset points",
                fontsize=7.0, ha="left", va="top")
    _save(fig, "fig05_scalability_profile", root / "results" / "publication_figures", root / "pictures")


def figure_walk_forward(root: Path) -> None:
    df = pd.read_csv(root / "results" / "empirical_rigor" / "tables" / "walk_forward_policy_results.csv")
    gc = df[df.Policy=="SC-PSD"].set_index("Fold")
    cd = df[df.Policy=="ConformalDiag"].set_index("Fold")
    folds = sorted(set(gc.index) & set(cd.index))
    delta = (gc.loc[folds, "MeanCost_bps"] - cd.loc[folds, "MeanCost_bps"])
    cov = gc.loc[folds, "SimultaneousCoverage"]
    lam = gc.loc[folds, "SelectedLambda"]

    fig, axes = plt.subplots(2, 1, figsize=(6.8, 5.0), sharex=True, constrained_layout=True,
                             gridspec_kw={"height_ratios": [1.1, 1]})
    axes[0].axhline(0, linestyle="--", linewidth=0.9)
    axes[0].stem(folds, delta, basefmt=" ", linefmt="-", markerfmt="o")
    axes[0].set_ylabel("SC-PSD - ConformalDiag\nmean cost (bps)")
    clean_axis(axes[0], "y")
    for f, d, l in zip(folds, delta, lam):
        axes[0].annotate(f"$\\lambda$={l:g}", (f, d), xytext=(0, 6 if d>=0 else -12),
                         textcoords="offset points", ha="center", fontsize=6.4)

    axes[1].plot(folds, cov, marker="o", linewidth=1.2)
    axes[1].axhline(0.90, linestyle="--", linewidth=0.9, label="90% target")
    axes[1].set_ylabel("Simultaneous coverage")
    axes[1].set_xlabel("Expanding walk-forward fold")
    axes[1].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100*v:.0f}%"))
    axes[1].set_xticks(folds)
    clean_axis(axes[1], "y")
    axes[1].legend(frameon=False, loc="lower right")
    panel_label(axes[0], "(a)"); panel_label(axes[1], "(b)")
    _save(fig, "fig06_walk_forward_validation", root / "results" / "publication_figures", root / "pictures")


def figure_transaction_cost_structure(root: Path) -> None:
    df = pd.read_csv(root / "results" / "empirical_rigor" / "tables" / "transaction_cost_stress_summary.csv")
    policies = ["ConformalDiag", "ResidualMV", "SC-PSD"]
    comps = ["HalfSpread_bps", "ExplicitFees_bps", "NonlinearImpact_bps", "Latency_bps", "AdverseSelection_bps", "StochasticSlippage_bps"]
    comp_labels = ["Half-spread", "Fees", "Nonlinear impact", "Latency", "Adverse selection", "Stochastic slippage"]
    hatches = ["", "//", "xx", "..", "++", "\\"]
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.85), constrained_layout=True)
    d20 = df[(np.isclose(df.Participation, 0.20)) & (df.Policy.isin(policies))].set_index("Policy").loc[policies]
    y=np.arange(len(policies)); left=np.zeros(len(policies)); bar_handles=[]
    for comp, label, hatch in zip(comps, comp_labels, hatches):
        vals=d20[comp].to_numpy(); bars=axes[0].barh(y, vals, left=left, label=label, height=0.62)
        for b in bars: b.set_hatch(hatch)
        bar_handles.append(bars[0]); left += vals
    axes[0].set_yticks(y, policies); axes[0].invert_yaxis(); axes[0].set_xlabel("Modeled stress cost (bps) at 20% participation")
    clean_axis(axes[0], "x")
    for yi, total in zip(y, d20["TotalStressCost_bps"]): axes[0].text(total+0.003, yi, f"{total:.3f}", va="center", fontsize=6.8)
    for policy in policies:
        g=df[df.Policy==policy].sort_values("Participation")
        axes[1].plot(100*g.Participation, g.NonlinearImpact_bps, marker=POLICY_MARKER[policy], linestyle=POLICY_LINE[policy], label=policy)
    axes[1].set_xlabel("Participation rate"); axes[1].set_ylabel("Nonlinear impact component (bps)")
    axes[1].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%")); clean_axis(axes[1], "both")
    axes[1].legend(frameon=False, loc="upper left")
    panel_label(axes[0], "(a)"); panel_label(axes[1], "(b)")
    axes[0].legend(bar_handles, comp_labels, frameon=False, fontsize=6.0, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.02), columnspacing=1.0)
    _save(fig, "fig07_transaction_cost_structure", root / "results" / "publication_figures", root / "pictures")

def figure_parameter_sensitivity(root: Path) -> None:
    df = pd.read_csv(root / "results" / "empirical_rigor" / "tables" / "parameter_sensitivity.csv")
    kappas=sorted(df.Kappa.unique()); marker_map={0.0:"o",0.4:"s",0.8:"^"}; line_map={0.0:"-",0.4:"--",0.8:"-."}
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.4), constrained_layout=True)
    for kappa in kappas:
        d=df[np.isclose(df.Kappa,kappa)]
        agg=d.groupby("Lambda").agg(mean_cost=("MeanCost_bps","mean"), low_cost=("MeanCost_bps","min"), high_cost=("MeanCost_bps","max"),
                                     mean_share=("MeanMaxShare","mean"), low_share=("MeanMaxShare","min"), high_share=("MeanMaxShare","max")).reset_index()
        axes[0].plot(agg.Lambda, agg.mean_cost, marker=marker_map[kappa], linestyle=line_map[kappa], label=rf"$\kappa$={kappa:g}")
        axes[0].fill_between(agg.Lambda, agg.low_cost, agg.high_cost, alpha=0.09)
        axes[1].plot(agg.Lambda, 100*agg.mean_share, marker=marker_map[kappa], linestyle=line_map[kappa], label=rf"$\kappa$={kappa:g}")
        axes[1].fill_between(agg.Lambda, 100*agg.low_share, 100*agg.high_share, alpha=0.09)
    axes[0].set_xlabel(r"PSD uncertainty price $\lambda$"); axes[0].set_ylabel("Mean execution cost (bps)")
    axes[1].set_xlabel(r"PSD uncertainty price $\lambda$"); axes[1].set_ylabel("Mean maximum venue share")
    axes[1].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    for ax in axes: ax.set_xticks(sorted(df.Lambda.unique())); clean_axis(ax,"both")
    panel_label(axes[0],"(a)"); panel_label(axes[1],"(b)")
    axes[0].legend(frameon=False, loc="upper left", ncol=3)
    axes[1].text(0.03,0.04,"Ribbons span nominal coverage 80%-95%",transform=axes[1].transAxes,fontsize=6.7)
    _save(fig, "fig08_parameter_sensitivity_frontiers", root / "results" / "publication_figures", root / "pictures")

def figure_regime_differences(root: Path) -> None:
    df = pd.read_csv(root / "results" / "empirical_rigor" / "tables" / "regime_robustness.csv")
    regimes=["Calm","Stress","HighVol","HighLatency","LiquidityDrought","HighCancellation"]
    gc=df[df.Policy=="SC-PSD"].set_index("Regime")
    cd=df[df.Policy=="ConformalDiag"].set_index("Regime")
    fig, axes=plt.subplots(1,3,figsize=(7.15,3.55),constrained_layout=True,sharey=True)
    specs=[("MeanCost_bps","Mean cost difference (bps)"),("SDCost_bps","SD difference (bps)"),("P95Cost_bps","P95 difference (bps)")]
    y=np.arange(len(regimes))[::-1]
    for ax,(col,label) in zip(axes,specs):
        vals=np.array([gc.loc[r,col]-cd.loc[r,col] for r in regimes])
        ax.axvline(0,linestyle="--",linewidth=0.9)
        ax.scatter(vals,y,s=28,marker="o")
        for v,yy in zip(vals,y): ax.plot([0,v],[yy,yy],linewidth=0.75,alpha=0.5)
        ax.set_xlabel(label)
        clean_axis(ax,"x")
    axes[0].set_yticks(y,regimes)
    panel_label(axes[0],"(a)"); panel_label(axes[1],"(b)"); panel_label(axes[2],"(c)")
    _save(fig,"fig09_regime_difference_profile",root/"results"/"publication_figures",root/"pictures")


def figure_lookahead_audit(root: Path) -> None:
    df=pd.read_csv(root/"results"/"empirical_rigor"/"tables"/"lookahead_alignment_audit.csv")
    labels={
        "Causal_Xt_to_Yt":"Causal $X_t\\rightarrow Y_t$",
        "Lagged_XtMinus1_to_Yt":"Lagged $X_{t-1}\\rightarrow Y_t$",
        "FutureShiftPlacebo_XtPlus1_to_Yt":"Future-shift placebo $X_{t+1}\\rightarrow Y_t$",
    }
    d=df.copy(); d["Label"]=d.Alignment.map(labels)
    y=np.arange(len(d))[::-1]
    fig,ax=plt.subplots(figsize=(6.25,2.65),constrained_layout=True)
    ax.scatter(d.MAE_bps,y,marker="o",s=30,label="MAE")
    ax.scatter(d.RMSE_bps,y,marker="s",s=30,label="RMSE")
    for yi,mae,rmse in zip(y,d.MAE_bps,d.RMSE_bps): ax.plot([mae,rmse],[yi,yi],linewidth=0.8,alpha=0.5)
    ax.set_yticks(y,d.Label)
    ax.set_xlabel("Prediction error (bps; lower is better)")
    clean_axis(ax,"x")
    ax.legend(frameon=False,loc="lower right",ncol=2)
    _save(fig,"fig10_lookahead_alignment_audit",root/"results"/"publication_figures",root/"pictures")


def figure_primary_path_dynamics(root: Path) -> None:
    raw=pd.read_csv(root/"data"/"synthetic_test_outputs.csv"); a_gc=pd.read_csv(root/"data"/"allocations_SC-PSD.csv"); a_cd=pd.read_csv(root/"data"/"allocations_ConformalDiag.csv")
    cost_delta=raw["realized_SC-PSD"]-raw["realized_ConformalDiag"]; share_delta=a_gc.max(axis=1)-a_cd.max(axis=1); win=50
    c=pd.Series(cost_delta).rolling(win,min_periods=20).mean(); s=pd.Series(share_delta).rolling(win,min_periods=20).mean(); x=raw["time"]
    fig,axes=plt.subplots(2,1,figsize=(7.0,4.75),sharex=True,constrained_layout=True)
    axes[0].plot(x,c,linewidth=1.15); axes[0].axhline(0,linestyle="--",linewidth=0.9)
    axes[0].set_ylabel("50-step rolling mean\ncost difference (bps)"); clean_axis(axes[0],"y")
    axes[1].plot(x,100*s,linewidth=1.15); axes[1].axhline(0,linestyle="--",linewidth=0.9)
    axes[1].set_ylabel("50-step rolling max-share\ndifference (percentage points)"); axes[1].set_xlabel("Synthetic test index"); clean_axis(axes[1],"y")
    panel_label(axes[0],"(a)"); panel_label(axes[1],"(b)")
    axes[0].text(0.01,0.94,"SC-PSD minus ConformalDiag",transform=axes[0].transAxes,fontsize=6.9,va="top")
    _save(fig,"fig11_primary_path_tradeoff_dynamics",root/"results"/"publication_figures",root/"pictures")

def figure_multiple_testing(root: Path) -> None:
    df=pd.read_csv(root/"results"/"empirical_rigor"/"tables"/"romano_wolf_parameter_family.csv").sort_values("MeanSaving_bps")
    y=np.arange(len(df))
    fig,ax=plt.subplots(figsize=(6.7,4.15),constrained_layout=True)
    ax.axvline(0,linestyle="--",linewidth=0.9)
    ax.scatter(df.MeanSaving_bps,y,s=26,marker="o")
    ax.set_yticks(y,[x.replace("lambda=","λ=").replace(",kappa=",", κ=") for x in df.Configuration])
    ax.set_xlabel("Mean saving versus ConformalDiag (bps; positive favors candidate)")
    clean_axis(ax,"x")
    xmax=ax.get_xlim()[1]
    for yi,pv in zip(y,df.RomanoWolfPValue):
        ax.text(xmax,yi,f"p_adj={pv:.3f}",ha="right",va="center",fontsize=6.6)
    _save(fig,"fig12_multiple_testing_adjustment",root/"results"/"publication_figures",root/"pictures")


def generate_all(root: str | Path) -> list[str]:
    root=Path(root).resolve()
    configure_publication_graphics()
    funcs=[
        figure_coverage_calibration,
        figure_monte_carlo_tradeoff,
        figure_distribution_shift,
        figure_graph_falsification,
        figure_scalability,
        figure_walk_forward,
        figure_transaction_cost_structure,
        figure_parameter_sensitivity,
        figure_regime_differences,
        figure_lookahead_audit,
        figure_primary_path_dynamics,
        figure_multiple_testing,
        figure_external_itch_proxy,
        figure_effect_size_ci_grid,
    ]
    for fn in funcs:
        fn(root)
    return [fn.__name__ for fn in funcs]


def figure_external_itch_proxy(root: Path) -> None:
    """Visualize the external Ji-Xu-Zhu NASDAQ-ITCH parameter-transfer exercise."""
    tables = root / "results" / "empirical_validation" / "tables"
    curves = pd.read_csv(tables / "external_itch_parameter_transfer_curves.csv")
    actions = pd.read_csv(tables / "external_itch_three_lit_action_surface.csv")
    selected = pd.read_csv(tables / "external_itch_three_lit_mv_transfer.csv")

    fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.55), constrained_layout=True)
    for venue, g in curves.groupby("Venue"):
        axes[0].plot(g.Quantity, g.PublishedMeanCostProxy, marker="o", label=venue)
    axes[0].set_xlabel("Single-venue test quantity")
    axes[0].set_ylabel("Published mean cost proxy")
    clean_axis(axes[0], "both")
    axes[0].legend(frameon=False, loc="upper left")
    # The data-provenance qualification belongs in the manuscript caption.
    # Keeping it outside the axes prevents annotation/series collisions.

    axes[1].scatter(actions.VarianceProxy, actions.MeanCostProxy, s=13, alpha=0.30, linewidths=0.25)
    markers = ["o", "s", "^", "D"]
    for marker, row in zip(markers, selected.itertuples(index=False)):
        axes[1].scatter(row.VarianceProxy, row.MeanCostProxy, s=43, marker=marker,
                        label=rf"$\rho$={row.RiskToleranceRho:g}")
    axes[1].set_xlabel("Published variance proxy")
    axes[1].set_ylabel("Published mean cost proxy")
    clean_axis(axes[1], "both")
    axes[1].legend(frameon=False, loc="upper right", ncol=2, fontsize=6.8)
    panel_label(axes[0], "(a)"); panel_label(axes[1], "(b)")
    _save(fig, "fig13_external_itch_parameter_transfer",
          root / "results" / "publication_figures", root / "pictures")


def figure_effect_size_ci_grid(root: Path) -> None:
    """Plot a readable primary slice of the paired-effect grid; archive the full grid in CSV."""
    df = pd.read_csv(root / "results" / "empirical_validation" / "tables" / "effect_size_grid_paired_ci.csv")
    d = df[np.isclose(df.Alpha, 0.10) & np.isclose(df.Lambda, 0.20)].copy()
    specs = ["Diagonal", "ResidualCov", "DynamicGraph", "PermutedGraph"]
    metrics = [
        ("MeanCost", "Mean cost (bps)", 1.0),
        ("DispersionSD", r"Cost SD ($10^{-3}$ bps)", 1000.0),
        ("TailCostCVaR95", "CVaR95 cost (bps)", 1.0),
        ("MaxVenueShare", "Max venue share (pp)", 100.0),
    ]
    marker = {"Diagonal": "o", "ResidualCov": "^", "DynamicGraph": "s", "PermutedGraph": "D"}
    offsets = {"Diagonal": -0.24, "ResidualCov": -0.08, "DynamicGraph": 0.08, "PermutedGraph": 0.24}
    cycle_colors = mpl.rcParams["axes.prop_cycle"].by_key().get("color", [None] * len(specs))
    spec_color = {spec: cycle_colors[i % len(cycle_colors)] for i, spec in enumerate(specs)}
    venues = [4, 8, 12]
    ybase = np.arange(len(venues))[::-1]
    # A 2x2 layout preserves readable tick spacing when the figure is placed at
    # normal journal text width; the previous 1x4 strip compressed four axes.
    fig, axes_grid = plt.subplots(2, 2, figsize=(7.15, 5.15), constrained_layout=True, sharey=True)
    axes = axes_grid.ravel()

    for ax, (metric, xlabel, scale) in zip(axes, metrics):
        for spec in specs:
            g = d[(d.Metric == metric) & (d.PSDSpec == spec)].set_index("VenueCount")
            for y0, m in zip(ybase, venues):
                row = g.loc[m]
                est = scale * float(row.Effect_PSD_minus_ConformalDiag)
                lo = scale * float(row.CI95_Lower)
                hi = scale * float(row.CI95_Upper)
                ax.errorbar(est, y0 + offsets[spec], xerr=np.array([[est-lo], [hi-est]]),
                            fmt=marker[spec], capsize=2.0, elinewidth=0.8, markeredgewidth=0.65,
                            color=spec_color[spec], label=spec if m == venues[0] else None)
        ax.axvline(0, linestyle="--", linewidth=0.85)
        ax.set_xlabel(r"$\Delta$ " + xlabel)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
        clean_axis(ax, "x")
    for ax in (axes[0], axes[2]):
        ax.set_yticks(ybase, [f"{m} venues" for m in venues])
        ax.tick_params(labelleft=True)
    for i, ax in enumerate(axes):
        # Keep panel letters inside the axes so they never compete with the
        # shared legend when the figure is reduced to journal text width.
        ax.text(0.01, 0.98, f"({chr(97+i)})", transform=ax.transAxes,
                fontweight="bold", fontsize=9.5, va="top", ha="left")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=4, loc="upper center",
               bbox_to_anchor=(0.5, 1.055), fontsize=7.1, columnspacing=1.3)
    _save(fig, "fig14_effect_size_confidence_intervals",
          root / "results" / "publication_figures", root / "pictures")
