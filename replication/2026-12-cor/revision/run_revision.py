"""Chronological simulation audit for the revised routing certificates."""
import sys
from pathlib import Path
import itertools
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.covariance import LedoitWolf
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'code'),str(ROOT/'empirical_validation'),str(ROOT/'revision')]
from gcsor.data import SimulationConfig, simulate_market
from gcsor.conformal import uncertainty_scale
from run_empirical_validation import OwnVenueRidge
from control import score,quantile,adaptive,batch_qp,cost,geometries,certificates
OUT=ROOT/'results'/'december_revision'; OUT.mkdir(parents=True,exist_ok=True)
SEEDS=list(range(20261201,20261221))

def prep(ds):
    X,Y=ds['features'],ds['cost']; n,m=Y.shape; a,b,c=int(.5*n),int(.7*n),int(.85*n)
    model=OwnVenueRidge(alpha=8).fit(X[:a],Y[:a]); mu=model.predict(X)
    scale=uncertainty_scale(X); residual=(Y-mu)/scale
    cov=LedoitWolf().fit(residual[a:b]).covariance_; sd=np.sqrt(np.maximum(np.diag(cov),1e-12)); corr=cov/np.outer(sd,sd)
    stress=X[:,:,[0,4,6,8]]; ref=np.maximum(np.median(stress[:a],axis=(0,1)),1e-8); stress=(np.maximum(stress,0)/ref).mean(2)
    return X,Y,mu,scale,corr,stress,a,b,c,model

def metrics(z,u):
    return dict(mean=z.mean(),sd=z.std(ddof=1),cvar=np.sort(z)[-max(1,int(np.ceil(.05*len(z)))):].mean(),max_share=u.max(1).mean(),churn=np.abs(np.diff(u,axis=0)).sum(1).mean()/2)

def run():
    rows=[]; grid=[]; diag=[]; paths=[]; haircut=[]; adaptive_rows=[]; adaptive_paths=[]
    for j,seed in enumerate(SEEDS):
        ds=simulate_market(SimulationConfig(n_steps=1200,n_venues=4,seed=seed)); X,Y,mu,scale,corr,stress,a,b,c,model=prep(ds)
        yt,mt,st=Y[c:],mu[c:],scale[c:]; cap=ds['capacity'][c:]; H=np.eye(4)[None,:,:]*ds['impact_diag'][c:,:,None]
        Ps=geometries(st,stress[c:],corr); zero=np.zeros_like(H); oracle=batch_qp(yt,H,cap); co=cost(yt,H,oracle)
        for side in ('two','upper'):
            q=quantile(score(Y[a:b],mu[a:b],scale[a:b],side),.1); r=q*st
            hit=score(yt,mt,st,side)<=q; upper_hit=np.all(yt<=mt+r,axis=1)
            configs=[('Mean',0,0,zero),('Calibrated',1,0,zero)]+[(k,1,.2,p) for k,p in Ps.items()]
            for k,beta,lam,P in configs:
                u=batch_qp(mt+beta*r,H+2*lam*P,cap); z=cost(yt,H,u)
                rows.append(dict(seed=seed,side=side,policy=k,beta=beta,lam=lam,qhat=q,width=r.mean(),coverage=hit.mean(),upper_coverage=upper_hit.mean(),route_upper_violation=(np.einsum('ni,ni->n',yt-mt-r,u)>1e-9).mean(),regret=(z-co).mean(),**metrics(z,u)))
                if side=='two' and k in ('Calibrated','Diagonal','Shrinkage','Fragility'):
                    w,bnd,old=certificates(mt,r,H,P,lam,beta,u,cap)
                    for t in range(len(yt)):
                        diag.append(dict(seed=seed,t=t,policy=k,covered=bool(hit[t]),regret=z[t]-co[t],exact=w[t],curvature=bnd[t],legacy=old[t]))
                if j==0:
                    for t in range(len(yt)):
                        paths.append(dict(seed=seed,t=t,side=side,policy=k,cost=z[t],**{f'u{i+1}':u[t,i] for i in range(4)}))
            if j<8:
                for beta,lam,k in itertools.product((0.,.5,1.,2.),(0.,.1,.2,.8),('Fragility','Shrinkage')):
                    P=Ps[k]; u=batch_qp(mt+beta*r,H+2*lam*P,cap); z=cost(yt,H,u)
                    grid.append(dict(seed=seed,side=side,beta=beta,lam=lam,policy=k,**metrics(z,u)))
        for f in (1.,.9,.8,.7):
            ok=(f*cap).sum(1)>=1.-1e-10; haircut.append(dict(seed=seed,haircut=f,feasible=ok.mean(),n=len(ok)))
        if j<8:
            initial=score(Y[a:b],mu[a:b],scale[a:b],'upper')
            for name,kwargs in [('reference',{}),('noise',{'noise_multiplier':1.55}),('level',{'cost_level_shift':.25}),('stress',{'stress_persist':.99,'calm_persist':.90})]:
                shift=simulate_market(SimulationConfig(n_steps=900,n_venues=4,seed=seed+1000,**kwargs)); xx=shift['features']; yy=shift['cost']; pp=model.predict(xx); ss=uncertainty_scale(xx); z=score(yy,pp,ss,'upper')
                for rule,clip in [('unprojected',None),('clipped',(.02,.30))]:
                    ar=adaptive(z,initial,clip=clip); finite=ar[:,6].astype(bool); miss=ar[:,3]; T=len(ar)
                    bound=max(.1+.01*(1-.1),1+.01*.1-.1)/(.01*T); err=abs(miss.mean()-.1)
                    correction=(ar[:,5].sum()-(ar[-1,4]-.1))/(.01*T)
                    adaptive_rows.append(dict(seed=seed,scenario=name,rule=rule,coverage=1-miss.mean(),fixed_coverage=(z<=quantile(initial,.1)).mean(),finite_fraction=finite.mean(),finite_coverage=1-miss[finite].mean() if finite.any() else np.nan,miscoverage_gap=err,bound=bound if clip is None else np.nan,identity_error=abs(miss.mean()-.1-correction)))
                    if j==0:
                        adaptive_paths.extend(dict(scenario=name,rule=rule,t=int(t),alpha=al,threshold=q,miss=int(e),next_alpha=nxt,projection=d,finite=bool(f)) for t,al,q,e,nxt,d,f in ar)
        print('seed',seed,flush=True)
    df=pd.DataFrame(rows); df.to_csv(OUT/'policy_seed_metrics.csv',index=False)
    df.groupby(['side','policy']).mean(numeric_only=True).drop(columns='seed').to_csv(OUT/'policy_summary.csv')
    effects=[]
    for (side,k),g in df.groupby(['side','policy']):
        base=df[(df.side==side)&(df.policy=='Calibrated')].set_index('seed')
        for metric in ('mean','sd','cvar','max_share','churn','regret'):
            x=g.set_index('seed')[metric]-base[metric]; mean=x.mean(); h=stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
            effects.append(dict(side=side,policy=k,metric=metric,mean=mean,lo=mean-h,hi=mean+h,n=len(x)))
    pd.DataFrame(effects).to_csv(OUT/'paired_effects.csv',index=False)
    pd.DataFrame(grid).to_csv(OUT/'beta_lambda_grid.csv',index=False)
    pd.DataFrame(diag).to_csv(OUT/'certificate_diagnostics.csv',index=False)
    pd.DataFrame(paths).to_csv(OUT/'first_seed_routes.csv',index=False)
    pd.DataFrame(haircut).to_csv(OUT/'capacity_haircut.csv',index=False)
    pd.DataFrame(adaptive_rows).to_csv(OUT/'adaptive_summary_by_seed.csv',index=False)
    pd.DataFrame(adaptive_paths).to_csv(OUT/'adaptive_paths_first_seed.csv',index=False)
    print(df.groupby(['side','policy'])[['mean','sd','max_share','churn','coverage','width']].mean().to_string())
if __name__=='__main__': run()
