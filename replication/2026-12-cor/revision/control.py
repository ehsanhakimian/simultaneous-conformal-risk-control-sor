"""Score calibration and regret certificates for box-constrained routing."""
from itertools import product
import numpy as np
from scipy.linalg import null_space


def score(y, mu, scale, side='two'):
    if np.any(np.asarray(scale) <= 0):
        raise ValueError('Scales must be strictly positive')
    z = (np.asarray(y) - mu) / scale
    return np.max(np.abs(z) if side == 'two' else np.maximum(z, 0), axis=-1)


def quantile(scores, alpha):
    """Use the augmented empirical quantile, including full and empty sets."""
    s = np.sort(np.asarray(scores, float))
    if not len(s) or not np.all(np.isfinite(s)):
        raise ValueError('Calibration scores must be finite and nonempty')
    if alpha <= 0:
        return np.inf
    if alpha >= 1:
        return -np.inf
    k = int(np.ceil((len(s) + 1) * (1 - alpha)))
    return float(s[k-1]) if k <= len(s) else np.inf


def adaptive(scores, initial, target=.1, gamma=.01, window=240, clip=None):
    """Predict before appending each score; log any projection correction."""
    history = list(np.asarray(initial, float)[-window:]); a = target; records = []
    for t, s in enumerate(scores):
        q = quantile(history, a); miss = int(s > q)
        raw = a + gamma * (target - miss)
        nxt = raw if clip is None else float(np.clip(raw, *clip))
        records.append((t, a, q, miss, nxt, nxt-raw, np.isfinite(q)))
        a = nxt; history.append(float(s)); history = history[-window:]
    return np.asarray(records, float)


def batch_qp(c, M, cap, quantity=1.):
    """Enumerate box faces for a batch of strictly convex QPs (small m only)."""
    c, M, cap = map(lambda z: np.asarray(z, float), (c, M, cap)); n, m = c.shape
    if m > 6 or np.any(cap < 0) or np.any(cap.sum(1) < quantity-1e-10):
        raise ValueError('Small feasible box-simplex problems only')
    best = np.full(n, np.inf); sol = np.zeros_like(c)
    for state in product((0,1,2), repeat=m):
        f = np.flatnonzero(np.asarray(state)==1); h = np.flatnonzero(np.asarray(state)==2)
        u = np.zeros_like(c); u[:,h] = cap[:,h]; rem = quantity-u.sum(1)
        if len(f):
            mat = np.zeros((n,len(f)+1,len(f)+1)); mat[:,:-1,:-1] = M[:,f][:,:,f]
            mat[:,-1,:-1] = mat[:,:-1,-1] = 1.
            rhs = np.column_stack((-c[:,f]-np.einsum('nij,nj->ni',M[:,f,:],u),rem))
            u[:,f] = np.linalg.solve(mat,rhs[...,None])[...,0][:,:-1]
        ok = (np.abs(u.sum(1)-quantity)<1e-8)&(u.min(1)>=-1e-8)&((u-cap).max(1)<=1e-8)
        val = cost(c,M,u); take = ok & (val < best)
        best[take], sol[take] = val[take], u[take]
    if not np.all(np.isfinite(best)):
        raise RuntimeError('No feasible candidate')
    return sol


def cost(y,H,u):
    return np.einsum('ni,ni->n',y,u)+.5*np.einsum('ni,nij,nj->n',u,H,u)


def trace_normalize(P):
    m = P.shape[-1]
    return P * (m / np.trace(P,axis1=-2,axis2=-1))[...,None,None]


def geometries(scale, stress, corr):
    """Match traces to separate penalty magnitude from matrix geometry."""
    n,m=scale.shape; w=scale/scale.mean(1,keepdims=True)
    W=np.eye(m)[None,:,:]*w[:,:,None]; diag=W@W; shrunk=W@corr@W
    v=w*stress; frag=.5*diag+.5*np.einsum('ni,nj->nij',v,v)
    return {k:trace_normalize(v) for k,v in [('Diagonal',diag),('Shrinkage',shrunk),('Fragility',frag)]}


def certificates(mu,r,H,P,lam,beta,u,cap):
    """Exact box regret, contrast-curvature bound and legacy bound (unit mass)."""
    n,m=mu.shape; B=null_space(np.ones((1,m))); M=H+2*lam*P; reduced=B.T@M@B
    bias=lam*(np.diagonal(P,axis1=1,axis2=2).max(1)-np.einsum('ni,nij,nj->n',u,P,u))
    worst=np.zeros(n); quad=np.zeros(n)
    for signs in product((-1,1),repeat=m):
        y=mu+r*np.array(signs); e=(mu+beta*r-y)@B
        value=.5*np.einsum('ni,ni->n',e,np.linalg.solve(reduced,e[...,None])[...,0])
        quad=np.maximum(quad,value); v=batch_qp(y,H,cap)
        worst=np.maximum(worst,cost(y,H,u)-cost(y,H,v))
    old=(beta+1)*r.max(1)+lam*np.linalg.eigvalsh(P)[:,-1]
    return worst,quad+bias,old
