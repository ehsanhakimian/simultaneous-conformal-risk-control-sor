"""Choose stable routes from a finite family under a common regret certificate."""
from itertools import product
import numpy as np
import pandas as pd
from scipy import stats
from run_revision import SEEDS, OUT, prep, metrics, SimulationConfig, simulate_market
from control import score,quantile,batch_qp,cost,geometries


def box_regret(mu,r,H,cap,alloc):
    """Compute all candidate certificates using the same corner oracle solves."""
    n,m=mu.shape; W=np.zeros((len(alloc),n))
    for signs in product((-1,1),repeat=m):
        y=mu+r*np.array(signs); oracle=batch_qp(y,H,cap); v=cost(y,H,oracle)
        for k,u in enumerate(alloc): W[k]=np.maximum(W[k],cost(y,H,u)-v)
    return W


from selection_core import select


def main():
    rows=[]; paths=[]
    for seed in SEEDS:
        ds=simulate_market(SimulationConfig(n_steps=1200,n_venues=4,seed=seed)); X,Y,mu,s,corr,stress,a,b,c,_=prep(ds)
        mt,yt,st=mu[c:],Y[c:],s[c:]; cap=ds['capacity'][c:]; H=np.eye(4)[None,:,:]*ds['impact_diag'][c:,:,None]
        q=quantile(score(Y[a:b],mu[a:b],s[a:b]),.1); r=q*st; hit=score(yt,mt,st)<=q; Ps=geometries(st,stress[c:],corr)
        names=['Calibrated']; alloc=[batch_qp(mt+r,H,cap)]
        for name,P in Ps.items():
            for lam in (.1,.2,.4,.8): names.append(f'{name}:{lam:g}'); alloc.append(batch_qp(mt+r,H+2*lam*P,cap))
        alloc=np.stack(alloc); W=box_regret(mt,r,H,cap,alloc); base=alloc[0]; oracle=batch_qp(yt,H,cap); oracle_cost=cost(yt,H,oracle)
        u,idx,eligible=select(alloc,W); cert=W[idx,np.arange(len(idx))]; z=cost(yt,H,u); bz=cost(yt,H,base)
        for name,v,vc,vw in [('Calibrated',base,bz,W[0]),('Certified',u,z,cert)]:
            rows.append(dict(seed=seed,policy=name,certificate=vw.mean(),regret=(vc-oracle_cost).mean(),covered_n=int(hit.sum()),violations=int(np.sum((vc-oracle_cost>vw+1e-8)&hit)),**metrics(vc,v)))
        for t in range(len(idx)): paths.append(dict(seed=seed,t=t,candidate=names[idx[t]],eligible=int(eligible[t]),covered=bool(hit[t]),certificate=cert[t],baseline_certificate=W[0,t],regret=z[t]-oracle_cost[t],max_share=u[t].max(),baseline_max_share=base[t].max(),cost=z[t],baseline_cost=bz[t]))
    df=pd.DataFrame(rows); df.to_csv(OUT/'certified_selection_seed_metrics.csv',index=False); pd.DataFrame(paths).to_csv(OUT/'certified_selection_decisions.csv',index=False)
    effects=[]; base=df[df.policy=='Calibrated'].set_index('seed'); cand=df[df.policy=='Certified'].set_index('seed')
    for col in ['mean','sd','cvar','max_share','churn','certificate','regret']:
        x=cand[col]-base[col]; v=x.mean(); h=stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x)); effects.append(dict(metric=col,mean=v,lo=v-h,hi=v+h))
    pd.DataFrame(effects).to_csv(OUT/'certified_selection_paired_ci.csv',index=False); print(df.groupby('policy').mean(numeric_only=True).to_string())
if __name__=='__main__': main()
