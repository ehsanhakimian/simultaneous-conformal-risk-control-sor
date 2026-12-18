"""Run the primary legacy simulation and save its numerical outputs."""

from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from gcsor.data import SimulationConfig, simulate_market, FEATURE_NAMES
from gcsor.graph import adjacency_from_features, normalize_adjacency, graph_uncertainty_matrix
from gcsor.model import GraphDiffusionRegressor
from gcsor.conformal import SimultaneousConformal, uncertainty_scale
from gcsor.router import solve_box_qp
from gcsor.backtest import build_adjacencies, run_policies
from gcsor.metrics import summarize_costs, risk_adjusted
from gcsor.stats import bootstrap_table


def risk_criterion(x: np.ndarray, tau: float=2.0) -> float:
    return float(np.mean(x) + tau*np.std(x,ddof=1))


def tune_graph_penalty(X, y, pred, r, cap, impact, static_A):
    lambdas=[0.0,0.02,0.05,0.10,0.20]
    kappas=[0.40,0.80]
    rows=[]
    if len(y) > 240:
        X,y,pred,r,cap,impact = X[-240:],y[-240:],pred[-240:],r[-240:],cap[-240:],impact[-240:]
    for lam in lambdas:
        for kappa in kappas:
            vals=[]
            maxshares=[]
            for t in range(len(y)):
                A=normalize_adjacency(adjacency_from_features(X[t]))
                Q=graph_uncertainty_matrix(r[t],A,kappa)
                H=np.diag(impact[t])
                u=solve_box_qp(pred[t]+r[t],H+2*lam*Q,cap[t])
                vals.append(float(y[t]@u + .5*np.sum(impact[t]*u*u)))
                maxshares.append(float(u.max()))
            vals=np.asarray(vals)
            rows.append({"lambda":lam,"kappa":kappa,"mean":vals.mean(),"sd":vals.std(ddof=1),
                         "criterion_tau2":risk_criterion(vals),"max_share":np.mean(maxshares)})
    df=pd.DataFrame(rows).sort_values(["criterion_tau2","max_share","lambda"]).reset_index(drop=True)
    best=df.iloc[0]
    return float(best["lambda"]),float(best["kappa"]),df


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",default=str(HERE.parent/"results"))
    ap.add_argument("--data-out",default=str(HERE.parent/"data"))
    ap.add_argument("--seed",type=int,default=20260901)
    ap.add_argument("--steps",type=int,default=3600)
    args=ap.parse_args()
    out=Path(args.out); tables=out/"tables"; figs=out/"figures"; data_out=Path(args.data_out)
    tables.mkdir(parents=True,exist_ok=True); figs.mkdir(parents=True,exist_ok=True); data_out.mkdir(parents=True,exist_ok=True)

    ds=simulate_market(SimulationConfig(n_steps=args.steps,seed=args.seed))
    X,Y=ds["features"],ds["cost"]
    T=len(X)
    n_train=int(.50*T); n_cal=int(.20*T); n_val=int(.15*T)
    sl_train=slice(0,n_train); sl_cal=slice(n_train,n_train+n_cal)
    sl_val=slice(n_train+n_cal,n_train+n_cal+n_val); sl_test=slice(n_train+n_cal+n_val,T)

    model=GraphDiffusionRegressor(alpha=8.0).fit(X[sl_train],Y[sl_train])
    pred=model.predict(X)
    Ah=build_adjacencies(X)
    scale=uncertainty_scale(X,Ah)
    conf=SimultaneousConformal(alpha=.10).fit(Y[sl_cal],pred[sl_cal],scale[sl_cal])
    half=conf.half_width(scale)
    coverage,marginal=conf.coverage(Y[sl_test],pred[sl_test],half[sl_test])
    mae=float(np.mean(np.abs(Y[sl_test]-pred[sl_test])))

    static_A=Ah[sl_train].mean(axis=0)
    lam,kappa,tuning=tune_graph_penalty(X[sl_val],Y[sl_val],pred[sl_val],half[sl_val],
                                        ds["capacity"][sl_val],ds["impact_diag"][sl_val],static_A)
    tuning.to_csv(tables/"validation_tuning.csv",index=False)

    costs,alloc=run_policies(X[sl_test],Y[sl_test],pred[sl_test],half[sl_test],
                            ds["capacity"][sl_test],ds["impact_diag"][sl_test],
                            lam=lam,kappa=kappa,static_A=static_A,include_falsification=True)
    summary=summarize_costs(costs,alloc)
    risk=risk_adjusted(summary)
    boot=bootstrap_table(costs,"ConformalDiag")
    summary.to_csv(tables/"main_results.csv",index=False)
    risk.to_csv(tables/"risk_adjusted.csv",index=False)
    boot.to_csv(tables/"paired_block_bootstrap.csv",index=False)

    # Regime-stratified cost table
    regime=ds["regime"][sl_test]
    rr=[]
    for name,x in costs.items():
        for z,label in [(0,"calm"),(1,"stress")]:
            mask=regime==z
            rr.append({"Policy":name,"Regime":label,"N":int(mask.sum()),"Mean":float(x[mask].mean()),
                       "SD":float(x[mask].std(ddof=1)),"P95":float(np.quantile(x[mask],.95))})
    pd.DataFrame(rr).to_csv(tables/"regime_results.csv",index=False)

    diagnostics={"seed":args.seed,"n_steps":T,"split":{"train":n_train,"calibration":n_cal,"validation":n_val,"test":T-(n_train+n_cal+n_val)},
                 "alpha":.10,"qhat":conf.qhat_,"test_mae_bps":mae,"test_simultaneous_coverage":coverage,
                 "test_marginal_coverage":marginal.tolist(),"mean_half_width_bps":half[sl_test].mean(axis=0).tolist(),
                 "selected_lambda":lam,"selected_kappa":kappa,"selection_criterion":"validation mean + 2*SD"}
    (tables/"diagnostics.json").write_text(json.dumps(diagnostics,indent=2))

    # Raw test output for exact audit/recalculation.
    raw=pd.DataFrame({"time":np.arange(sl_test.start,T),"regime":regime})
    for i in range(Y.shape[1]):
        raw[f"actual_cost_v{i+1}"]=Y[sl_test,i]
        raw[f"pred_cost_v{i+1}"]=pred[sl_test,i]
        raw[f"half_width_v{i+1}"]=half[sl_test,i]
        raw[f"capacity_v{i+1}"]=ds["capacity"][sl_test,i]
    for name,x in costs.items(): raw[f"realized_{name}"]=x
    raw.to_csv(data_out/"synthetic_test_outputs.csv",index=False)
    for name,a in alloc.items():
        pd.DataFrame(a,columns=[f"venue_{i+1}" for i in range(a.shape[1])]).to_csv(data_out/f"allocations_{name}.csv",index=False)

    # Generate manuscript figures from the centralized visualization module.
    sys.path.insert(0, str(HERE.parent / "visualization"))
    from publication import configure_publication_graphics, figure_primary_path_dynamics
    configure_publication_graphics()
    figure_primary_path_dynamics(HERE.parent)

    print(json.dumps(diagnostics,indent=2))
    print("\nMain results:\n",summary.to_string(index=False))

if __name__=="__main__":
    main()
