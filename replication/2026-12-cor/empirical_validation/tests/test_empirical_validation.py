"""Check the validation designs and input conventions."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "empirical_validation"))

from gcsor.data import SimulationConfig, simulate_market
from run_empirical_validation import adaptive_half_widths, residual_covariance, score_quantile


def test_simulation_defaults_preserve_declared_relational_parameters():
    cfg = SimulationConfig()
    assert cfg.neighbor_strength == 0.16
    assert cfg.correlation_weight == 0.42
    assert cfg.noise_multiplier == 1.0
    assert cfg.cost_level_shift == 0.0
    ds = simulate_market(SimulationConfig(n_steps=40, seed=17))
    assert ds["cost"].shape[0] == 40


def test_residual_covariance_is_symmetric_positive_definite():
    rng = np.random.default_rng(5)
    residuals = rng.normal(size=(200, 4))
    S = residual_covariance(residuals)
    assert np.allclose(S, S.T)
    assert np.linalg.eigvalsh(S).min() > 0


def test_adaptive_width_has_no_current_outcome_lookahead():
    rng = np.random.default_rng(11)
    y = rng.normal(size=(10, 3))
    pred = np.zeros_like(y)
    scale = np.ones_like(y)
    init = np.linspace(0.2, 1.4, 30)
    h1, _ = adaptive_half_widths(y, pred, scale, init, gamma=0.02, window=30)
    y2 = y.copy()
    y2[4] += 100.0
    h2, _ = adaptive_half_widths(y2, pred, scale, init, gamma=0.02, window=30)
    # The interval for decision t=4 is formed before observing y_4.
    assert np.allclose(h1[4], h2[4])
    # The surprise is allowed to affect future widths.
    assert np.any(np.abs(h1[5:] - h2[5:]) > 1e-12)


def test_finite_sample_score_quantile_is_order_statistic():
    x = np.array([4.0, 1.0, 3.0, 2.0])
    # n=4, alpha=.25 -> ceil(5*.75)=4th order statistic.
    assert score_quantile(x, 0.25) == 4.0


def test_score_quantile_extreme_alpha_is_infinite():
    x = np.array([4.0, 1.0, 3.0, 2.0])
    assert np.isinf(score_quantile(x, 0.01))


def test_external_itch_transfer_uses_lit_pools_only():
    from major_revision_extensions import JXZ_PARAMETERS
    assert set(JXZ_PARAMETERS["venue"]) == {"PSX", "BX", "NASDAQ"}
    assert len(JXZ_PARAMETERS) == 3


def test_residual_correlation_projection_is_psd():
    from major_revision_extensions import _residual_correlation
    rng = np.random.default_rng(331)
    R = rng.normal(size=(120, 5))
    C = _residual_correlation(R)
    assert np.allclose(C, C.T)
    assert np.linalg.eigvalsh(C).min() > -1e-10
