"""Test simultaneous conformal scores and calibration."""

import numpy as np
from gcsor.conformal import SimultaneousConformal

def test_finite_sample_quantile_rule():
    y=np.array([[0.],[1.],[2.],[3.]])
    pred=np.zeros_like(y)
    scale=np.ones_like(y)
    c=SimultaneousConformal(alpha=.25).fit(y,pred,scale)
    # ceil((4+1)*.75)=4 -> fourth order statistic
    assert c.qhat_ == 3.0


def test_extreme_alpha_uses_infinite_threshold():
    y=np.array([[0.],[1.],[2.],[3.]])
    pred=np.zeros_like(y)
    scale=np.ones_like(y)
    # n=4 and alpha=.01 imply ceil(5*.99)=5=n+1.
    c=SimultaneousConformal(alpha=.01).fit(y,pred,scale)
    assert np.isinf(c.qhat_)
