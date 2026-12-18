"""Check core simulator and routing invariants."""

import numpy as np
from gcsor.graph import graph_uncertainty_matrix
from gcsor.router import solve_box_qp

def test_graph_risk_psd():
    A=np.array([[.5,.3],[.3,.5]])
    Q=graph_uncertainty_matrix(np.array([.2,.4]),A,.8)
    assert np.linalg.eigvalsh(Q).min() > -1e-10

def test_router_conserves_and_respects_bounds():
    c=np.array([1.,1.1,1.3])
    M=np.eye(3)*.2
    cap=np.array([.45,.55,.60])
    u=solve_box_qp(c,M,cap)
    assert abs(u.sum()-1) < 1e-8
    assert np.all(u>=-1e-10)
    assert np.all(u<=cap+1e-10)


def test_execution_proxy_decision_regret_bound_on_rectangle_event():
    from gcsor.router import execution_proxy_decision_regret_bound

    pred = np.array([1.00, 1.08, 1.16])
    r = np.array([0.10, 0.08, 0.12])
    y = np.array([1.04, 1.01, 1.20])  # lies inside the simultaneous rectangle
    H = np.diag([0.18, 0.22, 0.20])
    P = np.array([[1.0, 0.15, 0.0], [0.15, 0.9, 0.08], [0.0, 0.08, 1.1]])
    cap = np.array([0.65, 0.65, 0.65])
    lam = 0.2
    u_sc = solve_box_qp(pred + r, H + 2.0 * lam * P, cap)
    u_or = solve_box_qp(y, H, cap)
    c_sc = float(y @ u_sc + 0.5 * u_sc @ H @ u_sc)
    c_or = float(y @ u_or + 0.5 * u_or @ H @ u_or)
    bound = execution_proxy_decision_regret_bound(r, u_or, P, lam=lam, beta=1.0)
    assert c_sc - c_or <= bound + 1e-9
