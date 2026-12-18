"""Execution-focused empirical audit for the SC-PSD manuscript.

The workflow adds execution-cost stresses, expanding walk-forward testing,
data-snooping controls, execution-savings diagnostics, regime analysis,
parameter sensitivity, and leakage checks. Uses controlled synthetic data only.
Nothing produced here should be described as historical exchange evidence.
"""

from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "empirical_validation"))
sys.path.insert(0, str(HERE))
from gcsor.conformal import SimultaneousConformal
from gcsor.data import SimulationConfig, simulate_market
from gcsor.graph import adjacency_from_features, graph_uncertainty_matrix, normalize_adjacency
from gcsor.router import solve_box_qp
from run_empirical_validation import OwnVenueRidge, base_pipeline, run_policy_set
from bootstrap import moving_block_mean_ci, romano_wolf_stepdown, white_reality_check
from cost_model import common_shocks, cost_components
from data_integrity import write_schema
from metrics import execution_savings_metrics
from walk_forward import run_walk_forward


def ensure_dirs(out: Path, data_out: Path):
    tables, figs = out / "tables", out / "figures"
    tables.mkdir(parents=True, exist_ok=True); figs.mkdir(parents=True, exist_ok=True); data_out.mkdir(parents=True, exist_ok=True)
    return tables, figs, data_out


def execution_realism_stress(tables, figs, data_out):
    ds, sl, _model, pred, _A, _scale, _conf, half, Sigma, eta, _grid = base_pipeline()
    _costs, alloc = run_policy_set(ds["features"][sl["test"]], ds["cost"][sl["test"]], pred[sl["test"]], half[sl["test"]],
                                   ds["capacity"][sl["test"]], ds["impact_diag"][sl["test"]], lam=.20, kappa=.40, Sigma=Sigma, eta=eta)
    X = ds["features"][sl["test"]]; shocks = common_shocks(len(X), X.shape[1])
    participations=[.01,.05,.10,.20]; rows=[]; raw=[]
    for p in participations:
        for name,u in alloc.items():
            comp=cost_components(X,u,p,shocks)
            rows.append({"Participation":p,"Policy":name,"MeanStressCost_bps":float(comp["TotalStressCost_bps"].mean())})
            tmp=comp.copy(); tmp.insert(0,"Policy",name); tmp.insert(0,"Participation",p); tmp.insert(0,"Decision",np.arange(len(tmp))); raw.append(tmp)
    rawdf=pd.concat(raw,ignore_index=True); rawdf.to_csv(data_out/"transaction_cost_decomposition_paths.csv",index=False)
    detail=rawdf.groupby(["Participation","Policy"],as_index=False).mean(numeric_only=True); detail.to_csv(tables/"transaction_cost_stress_summary.csv",index=False)
    summary=pd.DataFrame(rows)
    return detail


def walk_forward_block(tables,figs):
    results,meta=run_walk_forward(); results.to_csv(tables/"walk_forward_policy_results.csv",index=False); meta.to_csv(tables/"walk_forward_folds.csv",index=False)
    return results


def multiple_testing_block(tables):
    ds,sl,_model,pred,_A,_scale,_conf,half,_Sigma,_eta,_grid=base_pipeline(); te=range(sl["test"].start,sl["test"].stop,9)
    configs=[(lam,kap) for lam in [.10,.20,.40,.80] for kap in [0.,.4,.8]]; candidate=np.empty((len(list(te)),len(configs))); benchmark=np.empty(len(list(te)))
    for rr,t in enumerate(te):
        H=np.diag(ds["impact_diag"][t]); ub=solve_box_qp(pred[t]+half[t],H,ds["capacity"][t]); benchmark[rr]=float(ds["cost"][t]@ub+.5*np.sum(ds["impact_diag"][t]*ub*ub)); At=normalize_adjacency(adjacency_from_features(ds["features"][t]))
        for j,(lam,kap) in enumerate(configs):
            Q=graph_uncertainty_matrix(half[t],At,kap); u=solve_box_qp(pred[t]+half[t],H+2*lam*Q,ds["capacity"][t]); candidate[rr,j]=float(ds["cost"][t]@u+.5*np.sum(ds["impact_diag"][t]*u*u))
    names=[f"lambda={lam:g},kappa={kap:g}" for lam,kap in configs]; rc=white_reality_check(candidate,benchmark,block_length=18,reps=499); rw=romano_wolf_stepdown(candidate,benchmark,names,block_length=18,reps=499)
    rw.to_csv(tables/"romano_wolf_parameter_family.csv",index=False); (tables/"white_reality_check.json").write_text(json.dumps(rc,indent=2),encoding="utf-8"); return rw,rc


def execution_savings_block(tables):
    df=pd.read_csv(ROOT/"data"/"empirical_validation"/"expanded_primary_costs.csv"); benchmark=df["cost_ConformalDiag"].to_numpy(); rows=[]
    for c in [x for x in df.columns if x.startswith("cost_") and x != "cost_ConformalDiag"]:
        m=execution_savings_metrics(df[c].to_numpy(),benchmark); mean,lo,hi=moving_block_mean_ci(benchmark-df[c].to_numpy(),block_length=18,reps=999); m.update({"Policy":c.replace("cost_",""),"BlockBootstrapMeanSaving_bps":mean,"CI95Low_bps":lo,"CI95High_bps":hi}); rows.append(m)
    out=pd.DataFrame(rows); out.to_csv(tables/"execution_savings_diagnostics.csv",index=False); return out


def regime_block(tables,figs):
    ds=simulate_market(SimulationConfig(n_steps=3600,seed=20260901)); start=3060; X=ds["features"][start:]; raw=pd.read_csv(ROOT/"data"/"empirical_validation"/"expanded_primary_costs.csv")
    vol=X[:,:,6].mean(1); latency=X[:,:,8].mean(1); depth=X[:,:,1].mean(1); cancel=X[:,:,4].mean(1)
    masks={"Calm":raw["regime"].to_numpy()==0,"Stress":raw["regime"].to_numpy()==1,"HighVol":vol>=np.quantile(vol,.75),"HighLatency":latency>=np.quantile(latency,.75),"LiquidityDrought":depth<=np.quantile(depth,.25),"HighCancellation":cancel>=np.quantile(cancel,.75)}; rows=[]
    for regime,mask in masks.items():
        for c in [x for x in raw.columns if x.startswith("cost_")]:
            z=raw.loc[mask,c].to_numpy(); rows.append({"Regime":regime,"Policy":c.replace("cost_",""),"N":len(z),"MeanCost_bps":float(z.mean()),"SDCost_bps":float(z.std(ddof=1)),"P95Cost_bps":float(np.quantile(z,.95))})
    out=pd.DataFrame(rows); out.to_csv(tables/"regime_robustness.csv",index=False); return out


def parameter_sensitivity_block(tables,figs):
    ds,sl,_model,pred,A,scale,_conf,_half0,_Sigma,_eta,_grid=base_pipeline(); rows=[]
    for alpha in [.05,.10,.20]:
        conf=SimultaneousConformal(alpha=alpha).fit(ds["cost"][sl["cal"]],pred[sl["cal"]],scale[sl["cal"]]); half=conf.half_width(scale)
        for lam in [0.,.20,.40,.80]:
            for kap in [0.,.40,.80]:
                z=[]; maxshare=[]
                for t in range(sl["test"].start,sl["test"].stop,9):
                    H=np.diag(ds["impact_diag"][t]); Q=graph_uncertainty_matrix(half[t],A[t],kap); u=solve_box_qp(pred[t]+half[t],H+2*lam*Q,ds["capacity"][t]); z.append(float(ds["cost"][t]@u+.5*np.sum(ds["impact_diag"][t]*u*u))); maxshare.append(float(u.max()))
                z=np.asarray(z); rows.append({"Alpha":alpha,"NominalCoverage":1-alpha,"Lambda":lam,"Kappa":kap,"MeanCost_bps":float(z.mean()),"SDCost_bps":float(z.std(ddof=1)),"P95Cost_bps":float(np.quantile(z,.95)),"MeanMaxShare":float(np.mean(maxshare)),"MeanPlus2SD":float(z.mean()+2*z.std(ddof=1))})
    out=pd.DataFrame(rows); out.to_csv(tables/"parameter_sensitivity.csv",index=False); return out


def leakage_block(tables):
    ds=simulate_market(SimulationConfig(n_steps=3600,seed=20260901)); X,Y=ds["features"],ds["cost"]; designs={"Causal_Xt_to_Yt":(X[:-1],Y[:-1]),"Lagged_XtMinus1_to_Yt":(X[:-1],Y[1:]),"FutureShiftPlacebo_XtPlus1_to_Yt":(X[1:],Y[:-1])}; rows=[]
    for name,(xx,yy) in designs.items():
        n=len(xx); cut=int(.70*n); model=OwnVenueRidge(alpha=8.).fit(xx[:cut],yy[:cut]); pred=model.predict(xx[cut:]); err=yy[cut:]-pred; rows.append({"Alignment":name,"TrainN":cut,"TestN":n-cut,"MAE_bps":float(np.mean(np.abs(err))),"RMSE_bps":float(np.sqrt(np.mean(err*err)))})
    out=pd.DataFrame(rows); out.to_csv(tables/"lookahead_alignment_audit.csv",index=False); return out


def applicability_matrix(tables):
    rows=[
        ["Tick/LOB granularity","Partially implemented","Synthetic pre-decision microstructure panel + production MBO/MBP schema; no claim of real tick evidence."],
        ["Survivorship bias","Protocol implemented","Not statistically applicable to the fixed synthetic venue experiment; real security panels must retain historical exits/delistings."],
        ["Look-ahead bias","Implemented","Strict chronological folds, training-only scaling, separated calibration/validation/test, and a future-shift placebo audit."],
        ["Spread/fees/slippage/impact","Implemented as stress layer","Transparent cost decomposition with common random shocks and participation-sensitive nonlinear impact; real-data schema accepts clearing fees and transaction taxes when applicable; borrow cost remains an upstream strategy input; coefficients are synthetic, not exchange calibrated."],
        ["Walk-forward testing","Implemented","Seven expanding folds with separate calibration and validation windows."],
        ["Multiple testing","Implemented","White-style reality check and Romano-Wolf-style stepdown over a prespecified SC-PSD parameter family using moving-block bootstrap."],
        ["Sharpe/Sortino/IR/MDD","Adapted only","Reported as execution-savings diagnostics, not portfolio-return statistics; no annualization is imposed."],
        ["Fama-French alpha","Not applicable to core paper","SC-PSD routes a given parent order; it does not choose securities or claim return alpha. Factor tests belong to an upstream investment strategy."],
        ["Regime robustness","Implemented","Calm/stress plus high-volatility, high-latency, low-depth, and high-cancellation slices."],
        ["Parameter sensitivity","Implemented","36 prespecified alpha/lambda/kappa configurations evaluated on a deterministic every-third-decision diagnostic subset of the untouched primary test path; no reported primary model is retuned on it."],
        ["Economic interpretability","Implemented","Cost components, conformal width, impact, capacity, concentration, and graph-risk curvature remain separately auditable."],
    ]; out=pd.DataFrame(rows,columns=["Methodology","Status","Paper-specific treatment"]); out.to_csv(tables/"methodology_applicability_matrix.csv",index=False); return out


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--out",default=str(ROOT/"results"/"empirical_rigor")); ap.add_argument("--data-out",default=str(ROOT/"data"/"empirical_rigor")); args=ap.parse_args(); tables,figs,data_out=ensure_dirs(Path(args.out),Path(args.data_out))
    print("[1/8] execution-realism stress"); cost=execution_realism_stress(tables,figs,data_out)
    print("[2/8] expanding walk-forward"); wf=walk_forward_block(tables,figs)
    print("[3/8] multiple-testing controls"); rw,rc=multiple_testing_block(tables)
    print("[4/8] execution-savings diagnostics"); sav=execution_savings_block(tables)
    print("[5/8] regime robustness"); reg=regime_block(tables,figs)
    print("[6/8] parameter sensitivity"); sens=parameter_sensitivity_block(tables,figs)
    print("[7/8] look-ahead alignment audit"); leak=leakage_block(tables)
    print("[8/8] methodology/applicability + real-data schema"); app=applicability_matrix(tables); write_schema(HERE/"real_data_schema.json")
    summary={"walk_forward_folds":int(wf["Fold"].nunique()),"walk_forward_gc_mean_bps":float(wf.loc[wf.Policy=="SC-PSD","MeanCost_bps"].mean()),"walk_forward_diag_mean_bps":float(wf.loc[wf.Policy=="ConformalDiag","MeanCost_bps"].mean()),"white_reality_check":rc,"romano_wolf_min_p":float(rw["RomanoWolfPValue"].min()),"sensitivity_configurations":len(sens),"sensitivity_decision_subsample_stride":9,"leakage_audit":leak.to_dict(orient="records"),"stress_cost_rows":len(cost),"regime_rows":len(reg),"execution_savings":sav.to_dict(orient="records"),"methodology_rows":len(app)}
    (tables/"empirical_rigor_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    sys.path.insert(0, str(ROOT / "visualization"))
    from publication import (configure_publication_graphics, figure_walk_forward, figure_transaction_cost_structure,
                             figure_regime_differences, figure_parameter_sensitivity, figure_lookahead_audit,
                             figure_multiple_testing)
    configure_publication_graphics()
    figure_walk_forward(ROOT); figure_transaction_cost_structure(ROOT); figure_regime_differences(ROOT)
    figure_parameter_sensitivity(ROOT); figure_lookahead_audit(ROOT); figure_multiple_testing(ROOT)
    print(json.dumps(summary,indent=2))
if __name__=="__main__": main()
