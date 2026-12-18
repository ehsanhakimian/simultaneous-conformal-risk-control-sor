"""Numerical checks of the certificate identities and calibration endpoints."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
import numpy as np
from control import score,quantile,adaptive,batch_qp,cost,certificates
from gcsor.router import solve_box_qp


def test_score_and_endpoints():
    y=np.array([[1.,-3.],[2.,-1.]])
    z=np.zeros_like(y); s=np.ones_like(y)
    assert np.all(score(y,z,s,'upper')<=score(y,z,s,'two'))
    assert np.isinf(quantile([1,2],.01))
    assert quantile([1,2],1)==-np.inf


def test_batch_against_slsqp_and_certificate():
    rng=np.random.default_rng(42); n,m=12,4
    mu=rng.normal(size=(n,m)); r=rng.uniform(.05,.4,(n,m)); cap=np.full((n,m),.6)
    H=np.tile(np.eye(m),(n,1,1)); a=rng.normal(size=(n,m,m)); P=a@a.transpose(0,2,1); lam=.3
    u=batch_qp(mu+r,H+2*lam*P,cap)
    v=np.stack([solve_box_qp(mu[i]+r[i],H[i]+2*lam*P[i],cap[i]) for i in range(n)])
    assert np.max(np.abs(u-v))<2e-5
    w,b,o=certificates(mu,r,H,P,lam,1,u,cap)
    assert np.all(w<=np.minimum(b,o)+1e-8)
    y=mu+r*rng.uniform(-1,1,(n,m)); vo=batch_qp(y,H,cap)
    assert np.all(cost(y,H,u)-cost(y,H,vo)<=w+1e-8)


def test_adaptive_telescoping_and_clipping_counterexample():
    s=np.arange(1.,5001.)
    x=adaptive(s,[0.],gamma=.01,window=20)
    assert abs(x[:,3].mean()-.1+(x[-1,4]-.1)/(.01*len(x)))<1e-12
    assert abs(x[:,3].mean()-.1)<=.901/(.01*len(x))+1e-12
    p=adaptive(s,np.arange(-240.,0.),clip=(.02,.30),window=240)
    assert p[:,3].mean()>.95
    assert abs(p[:,3].mean()-.1-(p[:,5].sum()-(p[-1,4]-.1))/(.01*len(p)))<1e-12


def test_certificate_selection_constraints():
    from certified_selection import select
    routes=np.array([[[.8,.2],[.2,.8]],[[.5,.5],[.5,.5]],[[.6,.4],[.4,.6]]])
    W=np.array([[.4,.4],[.3,.5],[.4,.3]])
    u,i,_=select(routes,W)
    t=np.arange(2)
    assert np.all(W[i,t]<=W[0,t]+1e-10)
    assert np.all(u.max(1)<=routes[0].max(1)+1e-10)
