"""Evaluate allocation policies on chronological simulated market observations."""

from __future__ import annotations
import numpy as np
from .graph import adjacency_from_features, normalize_adjacency, graph_uncertainty_matrix
from .router import solve_box_qp, route_equal, route_greedy


def build_adjacencies(X: np.ndarray) -> np.ndarray:
    return np.stack([normalize_adjacency(adjacency_from_features(x)) for x in X])


def _realized_cost(y: np.ndarray, impact_diag: np.ndarray, u: np.ndarray) -> float:
    return float(y @ u + 0.5*np.sum(impact_diag*u*u))


def run_policies(X: np.ndarray, y: np.ndarray, pred: np.ndarray, r: np.ndarray,
                 capacity: np.ndarray, impact_diag: np.ndarray, *, lam: float,
                 kappa: float, beta: float = 1.0, static_A: np.ndarray | None = None,
                 include_falsification: bool = True) -> tuple[dict[str,np.ndarray],dict[str,np.ndarray]]:
    T,m = y.shape
    names=["ConformalDiag","GraphMean","SC-PSD","Greedy","Equal"]
    if include_falsification:
        names += ["StaticGraph","PermutedGraph"]
    costs={n:np.empty(T) for n in names}
    alloc={n:np.empty((T,m)) for n in names}
    perm=np.array([2,0,3,1]) if m==4 else np.roll(np.arange(m),1)

    for t in range(T):
        H=np.diag(impact_diag[t])
        A=normalize_adjacency(adjacency_from_features(X[t]))
        # Structural baselines
        u=solve_box_qp(pred[t]+beta*r[t],H,capacity[t]); alloc["ConformalDiag"][t]=u
        u2=solve_box_qp(pred[t],H,capacity[t]); alloc["GraphMean"][t]=u2
        Q=graph_uncertainty_matrix(r[t],A,kappa)
        u3=solve_box_qp(pred[t]+beta*r[t],H+2*lam*Q,capacity[t]); alloc["SC-PSD"][t]=u3
        ug=route_greedy(pred[t],capacity[t]); alloc["Greedy"][t]=ug
        ue=route_equal(capacity[t]); alloc["Equal"][t]=ue
        if include_falsification:
            As=static_A if static_A is not None else A
            Qs=graph_uncertainty_matrix(r[t],As,kappa)
            us=solve_box_qp(pred[t]+beta*r[t],H+2*lam*Qs,capacity[t]); alloc["StaticGraph"][t]=us
            Ap=A[np.ix_(perm,perm)]
            Qp=graph_uncertainty_matrix(r[t],Ap,kappa)
            up=solve_box_qp(pred[t]+beta*r[t],H+2*lam*Qp,capacity[t]); alloc["PermutedGraph"][t]=up
        for n in names:
            costs[n][t]=_realized_cost(y[t],impact_diag[t],alloc[n][t])
    return costs,alloc
