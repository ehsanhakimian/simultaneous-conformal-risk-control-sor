"""Diagonal-impact oracle and regret brackets for finite rectangular sets."""
from itertools import product
import numpy as np
from scipy.optimize import minimize_scalar


def diagonal_oracle(y,h,cap,q=1.):
    """Return the feasible allocation, primal value and dual lower bound."""
    y=np.atleast_2d(np.asarray(y,float)); h=np.broadcast_to(h,y.shape); cap=np.broadcast_to(cap,y.shape)
    if np.any(h<=0) or np.any(cap<0) or np.any(cap.sum(1)<q):
        raise ValueError('Positive impact and feasible nonnegative caps required')
    lo=y.min(1)-1.; hi=(y+h*cap).max(1)+1.
    for _ in range(50):
        t=(lo+hi)/2; v=np.clip((t[:,None]-y)/h,0,cap)
        short=v.sum(1)<q; lo=np.where(short,t,lo); hi=np.where(short,hi,t)
    t=(lo+hi)/2; v=np.clip((t[:,None]-y)/h,0,cap)
    dual=t*q+np.sum((y-t[:,None])*v+.5*h*v*v,axis=1)
    # Repair the residual mass within the box.
    for j in range(y.shape[1]):
        v[:,j]+=np.clip(q-v.sum(1),-v[:,j],cap[:,j]-v[:,j])
    return v,np.sum(y*v+.5*h*v*v,axis=1),dual


def vertex_bracket(u,lower,upper,h,cap,q=1.,exact=False):
    """Use all corners or a fixed subset of at most 2m+2 corners."""
    m=len(u); eye=np.eye(m,dtype=bool)
    bits=np.array(list(product((False,True),repeat=m)),bool) if exact else np.unique(np.vstack([eye,~eye,np.zeros((1,m),bool),np.ones((1,m),bool)]),axis=0)
    y=np.where(bits,upper,lower); _,p,d=diagonal_oracle(y,h,cap,q)
    c=y@u+.5*np.dot(h,u*u)
    return max(0.,float(np.max(c-p))),max(0.,float(np.max(c-d))),len(y)


def separable_upper(u,lower,upper,h,cap,q=1.):
    """Relax the oracle mass equality; every multiplier gives an upper bound."""
    u,l,b,h,c=map(lambda z:np.asarray(z,float),(u,lower,upper,h,cap))
    if np.any(h<=0) or np.any(l>b) or np.any(u< -1e-10) or np.any(u>c+1e-10) or abs(u.sum()-q)>1e-8:
        raise ValueError('Invalid route, box or diagonal impact')
    u=np.clip(u,0,c)
    def dual(nu):
        v0=np.clip((-b-nu)/h,0,u); v1=np.clip((-l-nu)/h,u,c)
        a=b*(u-v0)-.5*h*v0*v0-nu*v0; z=l*(u-v1)-.5*h*v1*v1-nu*v1
        return float(.5*np.dot(h,u*u)+nu*q+np.maximum(a,z).sum())
    lo=float(np.min(-b-h*c)-1); hi=float(np.max(-l)+1)
    opt=minimize_scalar(dual,bounds=(lo,hi),method='bounded',options={'xatol':1e-10})
    return max(0.,min(dual(lo),dual(hi),dual(opt.x)))


def asymmetric_widths(y_train,mu_train,s_train,y_cal,mu_cal,s_cal,s_test,alpha=.1):
    """Freeze pooled side-specific scales on training residuals before calibration."""
    from control import quantile
    z=(y_train-mu_train)/s_train
    a=max(.1,float(np.quantile(np.maximum(-z,0),.9))); b=max(.1,float(np.quantile(np.maximum(z,0),.9)))
    z=(y_cal-mu_cal)/s_cal
    k=quantile(np.max(np.maximum(np.maximum(-z,0)/a,np.maximum(z,0)/b),axis=1),alpha)
    return k*a*s_test,k*b*s_test,a,b
