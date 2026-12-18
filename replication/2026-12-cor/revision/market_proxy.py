"""Prepare a real BTC/USD quote-proxy study from archived top-five books.

This is a non-trading pipeline. The dates and split are fixed before analysis.
No market outcomes are created unless genuine input files are supplied.
"""
from pathlib import Path
import argparse, gzip, hashlib, json, urllib.request, zipfile
from itertools import product
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.covariance import LedoitWolf
from control import score,quantile,batch_qp,cost,geometries
from scalable_certificates import asymmetric_widths
from selection_core import select

ROOT=Path(__file__).resolve().parents[1]
# Two USD-denominated spot books, not USD versus USDT or derivatives.
VENUES={'kraken':'XBT-USD','bitstamp':'BTCUSD'}
DATES=[f'2026-{m:02d}-01' for m in range(3,13)]
STEP=10_000_000; AGE=2_000_000 # microseconds
FIELDS=['local_timestamp','timestamp']+[f'{side}[{i}].{key}' for side in ('asks','bids') for i in range(5) for key in ('price','amount')]


def digest(path):
    with open(path,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def file_name(base,venue,date): return base/f'{venue}_{date}.csv.gz'


def dataset_symbol(venue, date):
    # Tardis metadata records the Kraken identifier change on 10 July 2026.
    return 'BTC-USD' if venue == 'kraken' and date >= '2026-07-10' else VENUES[venue]


def csv_symbol(venue, date):
    symbol = dataset_symbol(venue, date)
    return symbol.replace('-', '/') if venue == 'kraken' else symbol


def url(venue,date):
    return f'https://datasets.tardis.dev/v1/{venue}/book_snapshot_5/{date.replace("-","/")}/{dataset_symbol(venue,date)}.csv.gz'


def download(base, dates=DATES):
    base.mkdir(parents=True,exist_ok=True)
    for date in dates:
        for venue in VENUES:
            path=file_name(base,venue,date)
            if path.exists():
                print("Existing file:",path,flush=True); continue
            tmp=path.with_suffix('.partial')
            print('Downloading',venue,date,flush=True)
            with urllib.request.urlopen(url(venue,date),timeout=120) as r, open(tmp,'wb') as f:
                while block:=r.read(1024*1024): f.write(block)
            with gzip.open(tmp,"rt") as check:
                if not check.readline().strip(): raise ValueError(f"Empty input: {tmp}")
            tmp.rename(path)


def reduce_book(path,date,venue=None):
    """Keep the last observed update at each decision grid point, using arrival time."""
    day=int(pd.Timestamp(date,tz='UTC').value//1000); end=day+86_400_000_000
    parts=[]; total=0; invalid=0
    columns=FIELDS if venue is None else FIELDS+["exchange","symbol"]
    for x in pd.read_csv(path,usecols=columns,chunksize=200_000):
        if venue is not None and not (x.exchange.eq(venue)&x.symbol.eq(csv_symbol(venue,date))).all():
            raise ValueError(f"Wrong exchange or instrument in {path}")
        total+=len(x); loc=x.local_timestamp; stamp=x.timestamp
        # No cross-day carry or stale forward fill. Timestamp discrepancies are counted.
        valid=(loc>=day)&(loc<end)&(stamp<=loc)&(x['asks[0].price']>x['bids[0].price'])&(x['bids[0].price']>0)
        for col in FIELDS[2:]: valid &= np.isfinite(x[col]) & (x[col]>0)
        for i in range(1,5): valid &= (x[f'asks[{i}].price']>=x[f'asks[{i-1}].price'])&(x[f'bids[{i}].price']<=x[f'bids[{i-1}].price'])
        invalid+=int((~valid).sum()); x=x.assign(valid=valid)
        x=x[(loc>=day)&(loc<end)].copy()
        x['grid']=((x.local_timestamp+STEP-1)//STEP)*STEP
        x=x[(x.grid<end)&(x.grid-x.local_timestamp<=AGE)]
        parts.append(x.sort_values('local_timestamp',kind='stable').drop_duplicates('grid',keep='last'))
    if not parts: raise ValueError(f'No input rows: {path}')
    x=pd.concat(parts).sort_values('local_timestamp',kind='stable').drop_duplicates('grid',keep='last').set_index('grid').sort_index()
    x=x[x.valid]
    if x.empty: raise ValueError(f'No valid recent snapshots: {path}')
    ask=x['asks[0].price']; bid=x['bids[0].price']; mid=(ask+bid)/2
    ad=x[[f'asks[{i}].amount' for i in range(5)]].sum(1); bd=x[[f'bids[{i}].amount' for i in range(5)]].sum(1)
    out=pd.DataFrame({'ask':ask,'mid':mid,'spread':1e4*(ask-bid)/mid,'ask_depth':ad,'imbalance':(bd-ad)/(bd+ad),'age':(x.index-x.local_timestamp)/1e6,'slope':1e4*(x['asks[4].price']-ask)/mid})
    return out,dict(rows=total,invalid=invalid,grid_rows=len(out),sha256=digest(path))


def prepare(base,out):
    out.mkdir(parents=True,exist_ok=True); aligned=[]; provenance=[]; quality=[]
    for date in DATES:
        books={}
        for venue in VENUES:
            path=file_name(base,venue,date)
            if not path.exists(): raise FileNotFoundError(f'Missing {path}; acquire all declared dates first')
            b,meta=reduce_book(path,date,venue); books[venue]=b; provenance.append(dict(venue=venue,date=date,url=url(venue,date),**meta))
        joined=pd.concat(books,axis=1,join='inner').sort_index()
        ref=joined.loc[:,(slice(None),'mid')].median(axis=1)
        # Label at t+10s, not the next available row across a gap.
        next_index=joined.index+STEP
        for venue in VENUES:
            future=joined[(venue,'ask')].reindex(next_index).to_numpy()
            joined[(venue,'target')]=1e4*(future/ref.to_numpy()-1.)
            joined[(venue,'dislocation')]=1e4*(joined[(venue,'mid')]/ref-1.)
        joined=joined.dropna()
        for venue in VENUES:
            b=joined[venue]; consecutive=b.index.to_series().diff().eq(STEP); ret=1e4*np.log(b.mid).diff()[consecutive]
            quality.append(dict(date=date,venue=venue,aligned=len(b),spread_median_bps=b.spread.median(),spread_p95_bps=b.spread.quantile(.95),ask_depth_median_btc=b.ask_depth.median(),imbalance_mean=b.imbalance.mean(),imbalance_sd=b.imbalance.std(),age_median_s=b.age.median(),mid_return_sd_bps=ret.std(),dislocation_sd_bps=b.dislocation.std()))
        if len(joined)<100: raise ValueError(f'Fewer than 100 aligned decisions on {date}')
        joined.columns=['__'.join(c) for c in joined.columns]
        joined['date']=date; joined['grid_us']=joined.index; aligned.append(joined.reset_index(drop=True))
    panel=pd.concat(aligned,ignore_index=True);  panel.to_csv(out/'aligned_proxy_panel.csv.gz',index=False,compression='gzip')
    pd.DataFrame(quality).to_csv(out/'market_proxy_book_summary.csv',index=False)
    (out/'input_provenance.json').write_text(json.dumps(provenance,indent=2)); print(panel.groupby('date').size())


def evaluate(out):
    """Fit on first five dates, calibrate next two, reserve one validation and two test days."""
    x=pd.read_csv(out/'aligned_proxy_panel.csv.gz'); cols=['spread','ask_depth','imbalance','age','slope','dislocation']
    X=np.stack([x[[f'{v}__{k}' for k in cols]].to_numpy() for v in VENUES],axis=1)
    Y=np.stack([x[f'{v}__target'].to_numpy() for v in VENUES],axis=1)
    train=x.date.isin(DATES[:5]).to_numpy(); cal=x.date.isin(DATES[5:7]).to_numpy(); test=x.date.isin(DATES[8:]).to_numpy(); m=len(VENUES)
    if min(train.sum(),cal.sum(),test.sum())<100: raise ValueError('Insufficient aligned observations in a split')
    design=np.hstack([X.reshape(-1,len(cols)),np.tile(np.eye(m),(len(X),1))]); mask=np.repeat(train,m)
    scaler=StandardScaler().fit(design[mask]); Z=scaler.transform(design); model=Ridge(alpha=8).fit(Z[mask],Y[train].ravel()); mu=model.predict(Z).reshape(-1,m)
    # Scale is previsible and strictly positive; no future target enters it.
    scale=.2+.5*X[:,:,0]+.1*np.abs(X[:,:,5]); cov=LedoitWolf().fit(((Y-mu)/scale)[cal]).covariance_; sd=np.sqrt(np.maximum(np.diag(cov),1e-12)); corr=cov/np.outer(sd,sd)
    stress=1+X[:,:,0]/max(np.median(X[train,:,0]),1e-6)+X[:,:,3]/2
    results=[]; decision=[]
    h=np.tile(.1*np.eye(m),(test.sum(),1,1)); cap=np.minimum(1.,X[test,:,1]/.05)
    feasible=cap.sum(1)>=1.
    raw_dates=x.date.to_numpy()[test]; dates=raw_dates[feasible]; ts=x.grid_us.to_numpy()[test][feasible]
    h=h[feasible]; cap=cap[feasible]; mt=mu[test][feasible]; yt=Y[test][feasible]; st=scale[test][feasible]
    P=geometries(st,stress[test][feasible],corr)
    if any((dates==day).sum()<100 for day in DATES[8:]): raise ValueError('Too few feasible decisions on a test day')
    oracle=cost(yt,h,batch_qp(yt,h,cap)); qtwo=quantile(score(Y[cal],mu[cal],scale[cal]),.1)
    qupper=quantile(score(Y[cal],mu[cal],scale[cal],'upper'),.1)
    rl,ru,_,_=asymmetric_widths(Y[train],mu[train],scale[train],Y[cal],mu[cal],scale[cal],st)
    def record(side,name,u,low,high,W):
        z=cost(yt,h,u); hit=np.all((yt>=mt-low)&(yt<=mt+high),axis=1)
        miss=np.sum((yt-mt-high)*u,axis=1)>1e-8
        for i,t in enumerate(ts):
            decision.append(dict(date=dates[i],grid_us=int(t),side=side,policy=name,cost=z[i],coverage=bool(hit[i]),max_share=u[i].max(),regret=z[i]-oracle[i],certificate=W[i],**{f'weight_{v}':u[i,j] for j,v in enumerate(VENUES)}))
        for date in DATES[8:]:
            k=dates==date; ix=np.flatnonzero(k); consecutive=np.diff(ts[ix])==STEP
            churn=.5*np.abs(np.diff(u[ix],axis=0)).sum(1); zz=z[k]
            results.append(dict(date=date,side=side,policy=name,n=len(ix),mean=zz.mean(),sd=zz.std(ddof=1),tail_mean=np.sort(zz)[-max(1,int(np.ceil(.05*len(zz)))):].mean(),coverage=hit[k].mean(),upper_coverage=np.all(yt[k]<=mt[k]+high[k],axis=1).mean(),route_upper_misses=miss[k].mean(),mean_width=high[k].mean(),max_share=u[k].max(1).mean(),churn=churn[consecutive].mean() if consecutive.any() else np.nan,regret=(z[k]-oracle[k]).mean(),certificate=np.mean(W[k]) if np.isfinite(W[k]).all() else np.nan,covered_violations=int(np.sum(hit[k]&(z[k]-oracle[k]>W[k]+1e-8))) if np.isfinite(W[k]).all() else None))
    for side,low,high in [('two',qtwo*st,qtwo*st),('upper',np.full_like(st,np.inf),qupper*st),('asymmetric',rl,ru)]:
        alloc=[batch_qp(mt+high,h,cap)]; names=['Calibrated']
        for name,p in P.items():
            for lam in (.1,.2,.4,.8):
                names.append(f'{name}:{lam:g}'); alloc.append(batch_qp(mt+high,h+2*lam*p,cap))
        alloc=np.stack(alloc); W=np.full((len(alloc),len(yt)),np.nan)
        if side!='upper':
            W[:]=0
            for bits in product((False,True),repeat=m):
                y=mt+np.where(bits,high,-low); v=cost(y,h,batch_qp(y,h,cap))
                for j,u in enumerate(alloc): W[j]=np.maximum(W[j],cost(y,h,u)-v)
        for j,name in enumerate(names):
            if name=='Calibrated' or name.endswith(':0.2'): record(side,name,alloc[j],low,high,W[j])
        if side!='upper':
            chosen=np.empty_like(alloc[0]); cert=np.empty(len(yt)); boundaries=np.r_[0,np.flatnonzero((dates[1:]!=dates[:-1])|(np.diff(ts)!=STEP))+1,len(ts)]
            for a,b in zip(boundaries[:-1],boundaries[1:]):
                v,j,_=select(alloc[:,a:b],W[:,a:b]); chosen[a:b]=v; cert[a:b]=W[j,np.arange(a,b)]
            assert np.all(cert<=W[0]+1e-8) and np.all(chosen.max(1)<=alloc[0].max(1)+1e-8)
            record(side,'Certified',chosen,low,high,cert)
    pd.DataFrame(results).to_csv(out/'market_proxy_day_metrics.csv',index=False)
    pd.DataFrame(decision).to_csv(out/'market_proxy_decisions.csv.gz',index=False,compression='gzip')
    # The day-level table is the primary return artifact; raw/decision-level data stay local.
    pd.DataFrame([dict(date=d,aligned=int((raw_dates==d).sum()),feasible=int((dates==d).sum())) for d in DATES[8:]]).to_csv(out/'market_proxy_feasibility.csv',index=False)
    (out/'market_proxy_design.json').write_text(json.dumps(dict(venues=VENUES,dataset_symbols_by_date={d:{v:dataset_symbol(v,d) for v in VENUES} for d in DATES},dates=DATES,train=int(train.sum()),cal=int(cal.sum()),validation=int(x.date.isin(DATES[7:8]).sum()),test=int(test.sum()),feasible_test=int(feasible.sum()),fee_assumption='zero explicit fee; quote proxy, not net execution',impact_assumption='fixed quadratic scenario, not estimated fills',horizon_seconds=10,quantity_btc=.05,split_days={'train':DATES[:5],'calibration':DATES[5:7],'reserved':DATES[7:8],'test':DATES[8:]}),indent=2))
    print(pd.DataFrame(results).to_string(index=False))


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('action',choices=['probe','pilot','download','prepare','evaluate','all','return']); p.add_argument('--raw',type=Path,default=ROOT/'market_raw_private'); p.add_argument('--out',type=Path,default=ROOT/'market_derived_private'); p.add_argument('--confirm-terms',action='store_true',help='Confirm you have checked applicable provider and exchange terms'); a=p.parse_args()
    if a.action in ('probe','pilot','download','all','return') and not a.confirm_terms: p.error('Review provider/exchange terms first, then pass --confirm-terms')
    if a.action=='probe':
        for venue in VENUES:
            req=urllib.request.Request(url(venue,DATES[0]),method='HEAD')
            with urllib.request.urlopen(req,timeout=30) as response: print(venue,response.status,response.headers.get('Content-Length','unknown bytes'))
    if a.action=='pilot':
        download(a.raw,DATES[:1])
        for venue in VENUES:
            book,meta=reduce_book(file_name(a.raw,venue,DATES[0]),DATES[0],venue); print(venue,json.dumps(meta),flush=True)
    if a.action in ('download','all'): download(a.raw)
    if a.action in ('prepare','all'): prepare(a.raw,a.out)
    if a.action in ('evaluate','all'): evaluate(a.out)
    if a.action=='return':
        names=['market_proxy_day_metrics.csv','market_proxy_book_summary.csv','market_proxy_feasibility.csv','market_proxy_design.json','input_provenance.json']
        with zipfile.ZipFile(a.out/'MARKET_RESULTS_FOR_REVIEW.zip','w',zipfile.ZIP_DEFLATED) as z:
            for name in names: z.write(a.out/name,name)
        print(a.out/'MARKET_RESULTS_FOR_REVIEW.zip')
if __name__=='__main__': main()
