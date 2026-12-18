"""Solve capacity-constrained allocation problems for the routing policies."""

from __future__ import annotations

from itertools import product

import numpy as np
from scipy.optimize import minimize


def _objective(u: np.ndarray, c: np.ndarray, M: np.ndarray) -> float:
    """Evaluate the quadratic routing objective at allocation ``u``."""
    return float(c @ u + 0.5 * u @ M @ u)


def _enumeration_fallback(
    c: np.ndarray,
    M: np.ndarray,
    cap: np.ndarray,
    quantity: float,
) -> np.ndarray:
    """Solve small routing instances by enumerating active box constraints.

    The routine is used only when SLSQP does not return a verified feasible point.
    Its cost grows exponentially with the number of venues, so it is intentionally
    restricted to the small-dimensional experiments in this package.
    """
    m = len(c)
    best_u: np.ndarray | None = None
    best_val = np.inf
    tol = 2e-8

    # State 0 fixes a venue at zero, state 1 leaves it free, and state 2 fixes it
    # at its capacity. For each active set, solve the equality-constrained KKT system.
    for states in product((0, 1, 2), repeat=m):
        free = np.array([j for j, state in enumerate(states) if state == 1], dtype=int)
        upper = np.array([j for j, state in enumerate(states) if state == 2], dtype=int)
        fixed = np.array([j for j, state in enumerate(states) if state != 1], dtype=int)

        u = np.zeros(m)
        u[upper] = cap[upper]
        remaining = quantity - u.sum()
        if remaining < -tol:
            continue

        if len(free) == 0:
            if abs(remaining) <= tol:
                value = _objective(u, c, M)
                if value < best_val:
                    best_u, best_val = u.copy(), value
            continue

        reduced_linear = c[free].copy()
        if len(fixed):
            reduced_linear += M[np.ix_(free, fixed)] @ u[fixed]

        Mff = M[np.ix_(free, free)]
        kkt = np.block(
            [
                [Mff, np.ones((len(free), 1))],
                [np.ones((1, len(free))), np.zeros((1, 1))],
            ]
        )
        rhs = np.r_[-reduced_linear, remaining]
        try:
            solution = np.linalg.solve(kkt, rhs)
        except np.linalg.LinAlgError:
            solution = np.linalg.lstsq(kkt, rhs, rcond=None)[0]

        u[free] = solution[:-1]
        if np.any(u[free] < -tol) or np.any(u[free] - cap[free] > tol):
            continue

        u = np.clip(u, 0.0, cap)
        if abs(u.sum() - quantity) > 1e-6:
            continue

        value = _objective(u, c, M)
        if value < best_val:
            best_u, best_val = u.copy(), value

    if best_u is None:
        return route_equal(cap, quantity)
    return best_u


def solve_box_qp(
    c: np.ndarray,
    M: np.ndarray,
    capacity: np.ndarray,
    quantity: float = 1.0,
) -> np.ndarray:
    """Solve the convex routing quadratic program with conservation and box bounds.

    SLSQP receives the analytic gradient and is accepted only after an explicit
    feasibility check. A finite active-set search provides a deterministic fallback
    for the small venue counts considered in the experiments.
    """
    c = np.asarray(c, dtype=float)
    M_raw = np.asarray(M, dtype=float)
    M = 0.5 * (M_raw + M_raw.T)
    cap = np.asarray(capacity, dtype=float)

    if cap.sum() + 1e-10 < quantity:
        raise ValueError("infeasible capacity: sum(capacity) < quantity")

    x0 = route_equal(cap, quantity)

    def objective(u: np.ndarray) -> float:
        return float(c @ u + 0.5 * u @ M @ u)

    def gradient(u: np.ndarray) -> np.ndarray:
        return c + M @ u

    result = minimize(
        objective,
        x0,
        jac=gradient,
        method="SLSQP",
        bounds=[(0.0, float(value)) for value in cap],
        constraints={
            "type": "eq",
            "fun": lambda u: float(u.sum() - quantity),
            "jac": lambda u: np.ones_like(u),
        },
        options={"ftol": 1e-11, "maxiter": 80, "disp": False},
    )

    if result.success:
        u = np.clip(np.asarray(result.x, dtype=float), 0.0, cap)
        if abs(u.sum() - quantity) <= 2e-7:
            # Correct only residual floating-point mass, and never cross an active cap.
            error = quantity - u.sum()
            if abs(error) > 1e-12:
                if error > 0:
                    candidates = np.where(u < cap - 1e-9)[0]
                else:
                    candidates = np.where(u > 1e-9)[0]
                if len(candidates):
                    u[candidates[0]] += error
            return u

    return _enumeration_fallback(c, M, cap, quantity)


def route_equal(capacity: np.ndarray, quantity: float = 1.0) -> np.ndarray:
    """Allocate quantity as evenly as possible while respecting venue capacities."""
    cap = np.asarray(capacity, dtype=float)
    m = len(cap)
    u = np.zeros(m)
    remaining = quantity
    active = np.ones(m, dtype=bool)

    while remaining > 1e-12 and np.any(active):
        idx = np.where(active)[0]
        share = remaining / len(idx)
        add = np.minimum(share, cap[idx] - u[idx])
        u[idx] += add
        remaining = quantity - u.sum()
        active[idx[cap[idx] - u[idx] <= 1e-12]] = False
        if np.all(add <= 1e-14):
            break

    if remaining > 1e-8:
        raise ValueError("infeasible equal route")
    return u


def route_greedy(
    score: np.ndarray,
    capacity: np.ndarray,
    quantity: float = 1.0,
) -> np.ndarray:
    """Fill venues from lowest to highest score, subject to capacity limits."""
    order = np.argsort(score)
    u = np.zeros_like(np.asarray(score, dtype=float))
    left = quantity

    for j in order:
        amount = min(left, float(capacity[j]))
        u[j] = amount
        left -= amount
        if left <= 1e-12:
            break

    if left > 1e-8:
        raise ValueError("infeasible greedy route")
    return u


def execution_proxy_decision_regret_bound(
    half_width: np.ndarray,
    oracle_route: np.ndarray,
    P: np.ndarray,
    lam: float,
    beta: float = 1.0,
) -> float:
    """Return the SC-PSD execution-proxy decision-regret upper bound.

    On the simultaneous conformal event, Theorem 2 in the revised manuscript
    gives

        C_Y(u_SC) - C_Y(u_oracle)
        <= (beta + 1) r' u_oracle + lam u_oracle' P u_oracle.

    This helper evaluates the right-hand side.  It is intentionally separated
    from the solver so the diagnostic cannot use realized outcomes when forming
    a route.
    """
    r = np.asarray(half_width, dtype=float)
    u = np.asarray(oracle_route, dtype=float)
    P = 0.5 * (np.asarray(P, dtype=float) + np.asarray(P, dtype=float).T)
    return float((beta + 1.0) * (r @ u) + float(lam) * (u @ P @ u))
