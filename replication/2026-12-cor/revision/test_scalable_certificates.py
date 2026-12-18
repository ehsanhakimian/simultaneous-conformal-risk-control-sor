import numpy as np
from scalable_certificates import diagonal_oracle,vertex_bracket,separable_upper,asymmetric_widths
from control import batch_qp

def test_diagonal_oracle_and_bracket():
    rng=np.random.default_rng(91)
    for m in (2,4,8):
        y=rng.normal(size=m); h=rng.uniform(.1,2,m); cap=rng.uniform(.6,1,m)
        v,p,d=diagonal_oracle(y,h,cap); assert abs(v.sum()-1)<1e-10; assert p[0]-d[0]<1e-9
        if m<=4:
            H=np.diag(h)[None,:,:]; u=batch_qp(y[None,:],H,cap[None,:]); assert np.allclose(v,u,atol=1e-7)
        r=rng.uniform(.01,1,m); u=v[0]; l=y-r; b=y+2*r
        lo,hi,_=vertex_bracket(u,l,b,h,cap,exact=True); sub,_,_=vertex_bracket(u,l,b,h,cap)
        ub=separable_upper(u,l,b,h,cap); assert sub<=hi+1e-8 and lo<=ub+1e-8 and hi-lo<1e-8

def test_asymmetric_uses_training_only_scales():
    y=np.array([[-2.,1.],[-4.,2.],[1.,-3.]]); z=np.zeros_like(y); s=np.ones_like(y)
    l,u,a,b=asymmetric_widths(y,z,s,np.tile(y,(10,1)),np.tile(z,(10,1)),np.tile(s,(10,1)),s)
    assert a>b and np.all(l>u) and np.all(np.isfinite(l))
