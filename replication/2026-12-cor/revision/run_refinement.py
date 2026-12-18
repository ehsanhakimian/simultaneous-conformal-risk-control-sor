"""Compare asymmetric intervals and scalable certificates on controlled inputs."""
import time
import numpy as np
import pandas as pd
from scipy import stats
from run_revision import ROOT, SEEDS, prep, SimulationConfig, simulate_market
from control import score,quantile,batch_qp,cost,geometries
from scalable_certificates import asymmetric_widths,vertex_bracket,separable_upper,diagonal_oracle
OUT=ROOT/'results'/'refinement'; OUT.mkdir(parents=True,exist_ok=True)

def main():
    rows=[]
    for seed in SEEDS:
        ds=simulate_market(SimulationConfig(n_steps=1200,n_venues=4,seed=seed)); X,Y,mu,s,corr,stress,a,b,c,_=prep(ds)
        mt,yt,st=mu[c:],Y[c:],s[c:]; cap=ds['capacity'][c:]; h=ds['impact_diag'][c:]; H=np.eye(4)[None,:,:]*h[:,:,None]
        P=geometries(st,stress[c:],corr)['Diagonal']; M=H+.4*P
        r=quantile(score(Y[a:b],mu[a:b],s[a:b]),.1)*st
        l,u,am,ap=asymmetric_widths(Y[:a],mu[:a],s[:a],Y[a:b],mu[a:b],s[a:b],st)
        for name,rl,ru in [('Symmetric',r,r),('Asymmetric',l,u)]:
            v=batch_qp(mt+ru,M,cap); hit=np.all((yt>=mt-rl)&(yt<=mt+ru),axis=1)
            # Batch all observations at each corner rather than repeating scalar solves.
            from itertools import product
            cert=np.zeros(len(v))
            for signs in product((False,True),repeat=4):
                y=mt+np.where(signs,ru,-rl); _,_,dual=diagonal_oracle(y,h,cap); cert=np.maximum(cert,cost(y,H,v)-dual)
            _,oracle,_=diagonal_oracle(yt,h,cap); z=cost(yt,H,v)
            rows.append(dict(seed=seed,score=name,lower_width=rl.mean(),upper_width=ru.mean(),coverage=hit.mean(),certificate=cert.mean(),mean_cost=z.mean(),churn=.5*np.abs(np.diff(v,axis=0)).sum(1).mean(),violations=int(np.sum(hit&(z-oracle>cert+1e-8)))))
    df=pd.DataFrame(rows); df.to_csv(OUT/'asymmetric_seed_metrics.csv',index=False); df.groupby('score').mean(numeric_only=True).drop(columns='seed').to_csv(OUT/'asymmetric_summary.csv')
    base=df[df.score=='Symmetric'].set_index('seed'); cand=df[df.score=='Asymmetric'].set_index('seed'); effects=[]
    for k in ['lower_width','upper_width','coverage','certificate','mean_cost','churn']:
        x=cand[k]-base[k]; half=stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x)); effects.append(dict(metric=k,mean=x.mean(),lo=x.mean()-half,hi=x.mean()+half))
    pd.DataFrame(effects).to_csv(OUT/'asymmetric_paired_ci.csv',index=False)
    rng=np.random.default_rng(20261221); rows=[]
    for m in (4,8,12,16,32):
        for rep in range(12):
            mu=rng.normal(1,.2,m); r=rng.uniform(.1,.4,m); h=rng.uniform(.1,.5,m); cap=rng.uniform(.3,.8,m); v=diagonal_oracle(mu+r,h+.4,cap)[0][0]
            t=time.perf_counter(); lb,_,k=vertex_bracket(v,mu-r,mu+r,h,cap); ub=separable_upper(v,mu-r,mu+r,h,cap); bracket_ms=(time.perf_counter()-t)*1e3
            exl=exu=exact_ms=np.nan
            if m<=12:
                t=time.perf_counter(); exl,exu,_=vertex_bracket(v,mu-r,mu+r,h,cap,exact=True); exact_ms=(time.perf_counter()-t)*1e3
                assert lb<=exu+1e-8 and exl<=ub+1e-8 and exu-exl<1e-8
            assert lb<=ub+1e-8
            rows.append(dict(m=m,rep=rep,subset_vertices=k,lower=lb,upper=ub,exact_lower=exl,exact_upper=exu,bracket_ms=bracket_ms,exact_ms=exact_ms))
    df=pd.DataFrame(rows); df.to_csv(OUT/'scalability_instances.csv',index=False); df.groupby('m').mean(numeric_only=True).drop(columns='rep').to_csv(OUT/'scalability_summary.csv')
    print(pd.read_csv(OUT/'asymmetric_summary.csv').to_string(index=False)); print(pd.read_csv(OUT/'scalability_summary.csv').to_string(index=False))
if __name__=='__main__': main()
