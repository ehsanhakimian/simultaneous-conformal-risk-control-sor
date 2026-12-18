"""Repeat the legacy routing experiment across fixed random seeds."""

from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
from gcsor.data import SimulationConfig, simulate_market
from gcsor.model import GraphDiffusionRegressor
from gcsor.conformal import SimultaneousConformal, uncertainty_scale
from gcsor.backtest import build_adjacencies, run_policies
from gcsor.metrics import summarize_costs

def one(seed:int, steps:int, lam:float, kappa:float):
    ds=simulate_market(SimulationConfig(n_steps=steps,seed=seed)); X,Y=ds['features'],ds['cost']; T=len(X)
    a=int(.50*T); b=int(.70*T); c=int(.85*T)
    model=GraphDiffusionRegressor(alpha=8.0).fit(X[:a],Y[:a]); pred=model.predict(X)
    Ah=build_adjacencies(X); scale=uncertainty_scale(X,Ah)
    conf=SimultaneousConformal(.10).fit(Y[a:b],pred[a:b],scale[a:b]); half=conf.half_width(scale)
    costs,alloc=run_policies(X[c:],Y[c:],pred[c:],half[c:],ds['capacity'][c:],ds['impact_diag'][c:],
                            lam=lam,kappa=kappa,static_A=Ah[:a].mean(axis=0),include_falsification=False)
    summ=summarize_costs(costs,alloc)
    cov,_=conf.coverage(Y[c:],pred[c:],half[c:])
    rows=[]
    for _,r in summ.iterrows():
        rows.append({'seed':seed,'Policy':r.Policy,'Mean':r.Mean,'SD':r.SD,'P95':r.P95,'CVaR95':r.CVaR95,
                     'MaxShare':r.MaxShare,'Entropy':r.Entropy,'simultaneous_coverage':cov})
    return rows

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out',default=str(HERE.parent/'results/tables/multiseed.csv'))
    ap.add_argument('--steps',type=int,default=2400); ap.add_argument('--lambda_',type=float,default=.2); ap.add_argument('--kappa',type=float,default=.4)
    ap.add_argument('--seeds',nargs='+',type=int,default=[11,23,47,101,503,2026,20260901]); args=ap.parse_args()
    rows=[]
    for s in args.seeds: rows.extend(one(s,args.steps,args.lambda_,args.kappa))
    df=pd.DataFrame(rows); Path(args.out).parent.mkdir(parents=True,exist_ok=True); df.to_csv(args.out,index=False)
    agg=df.groupby('Policy').agg(Mean_mean=('Mean','mean'),Mean_sd=('Mean','std'),SD_mean=('SD','mean'),
        P95_mean=('P95','mean'),CVaR95_mean=('CVaR95','mean'),MaxShare_mean=('MaxShare','mean'),
        coverage_mean=('simultaneous_coverage','mean')).reset_index()
    agg.to_csv(Path(args.out).with_name('multiseed_summary.csv'),index=False)
    print(agg.to_string(index=False))
if __name__=='__main__': main()
