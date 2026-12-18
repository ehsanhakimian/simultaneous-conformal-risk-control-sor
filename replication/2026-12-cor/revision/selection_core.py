"""Finite candidate selection under reference-relative certificates."""
import numpy as np

def select(alloc, W, slack=0., tol=1e-10):
    """Baseline is candidate zero; constrain both worst regret and concentration."""
    share=alloc.max(2); n=alloc.shape[1]; selected=np.zeros(n,int); u=np.empty_like(alloc[0]); n_allowed=np.zeros(n,int)
    for t in range(n):
        eligible=np.flatnonzero((W[:,t]<=W[0,t]+slack+tol)&(share[:,t]<=share[0,t]+tol)); n_allowed[t]=len(eligible)
        if t==0: j=eligible[np.argmin(share[eligible,t])]
        else:
            delta=np.abs(alloc[eligible,t]-u[t-1]).sum(1)
            j=eligible[np.lexsort((share[eligible,t],delta))[0]]
        selected[t]=j; u[t]=alloc[j,t]
    return u,selected,n_allowed

