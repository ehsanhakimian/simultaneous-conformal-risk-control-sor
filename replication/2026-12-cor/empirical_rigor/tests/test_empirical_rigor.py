"""Check cost, resampling and timestamp diagnostics."""

import numpy as np
import pandas as pd
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "empirical_rigor"))
from metrics import execution_savings_metrics
from cost_model import common_shocks, cost_components
from bootstrap import white_reality_check, romano_wolf_stepdown
from data_integrity import validate_frame


def test_execution_savings_sign():
    m = execution_savings_metrics(np.array([1.,2.]), np.array([2.,3.]))
    assert m["MeanSaving_bps"] > 0


def test_cost_components_finite():
    X = np.ones((4,2,10)); u = np.full((4,2),.5)
    c = cost_components(X,u,.1,common_shocks(4,2))
    assert np.isfinite(c.to_numpy()).all()
    assert (c["TotalStressCost_bps"] > 0).all()


def test_multiple_testing_shapes():
    rng=np.random.default_rng(1); b=rng.normal(size=80); c=np.column_stack([b+.01,b-.01])
    rc=white_reality_check(c,b,reps=19)
    rw=romano_wolf_stepdown(c,b,["a","b"],reps=19)
    assert 0 <= rc["p_value"] <= 1 and len(rw)==2


def test_timestamp_integrity_rejects_future_receive_problem():
    df=pd.DataFrame({"exchange_timestamp":["2026-01-01T00:00:01Z"],"receive_timestamp":["2026-01-01T00:00:00Z"],
                     "venue":["A"],"symbol":["X"],"side":["B"],"bid":[1.],"ask":[1.1],"bid_size":[2.],"ask_size":[2.]})
    try:
        validate_frame(df,min_venues=1)
    except ValueError:
        return
    raise AssertionError("expected timestamp integrity failure")
