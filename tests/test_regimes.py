import numpy as np
import pandas as pd

from constance.regimes import bai_perron_breaks, local_projections, state_dependent_lp


def test_bai_perron_detects_two_breaks():
    rng = np.random.default_rng(12)
    t = np.arange(1, 121)
    x = rng.normal(0.0, 1.0, size=len(t))
    slope = np.where(t < 41, 0.5, np.where(t < 81, 2.5, -1.0))
    y = slope * x + rng.normal(0.0, 0.3, size=len(t))
    df = pd.DataFrame({"t": t, "x": x, "y": y})
    res = bai_perron_breaks(df, target="y", predictors=["x"], time_col="t", max_breaks=3, trim=0.15)
    assert res["optimal_breaks"] == 2
    assert abs(res["breaks"][0] - 41) <= 3
    assert abs(res["breaks"][1] - 81) <= 3


def test_local_projections_and_state_dependent():
    rng = np.random.default_rng(5)
    n = 200
    shock = rng.normal(0.0, 1.0, size=n)
    state = (np.arange(n) >= 100).astype(float)
    y = np.zeros(n)
    for t in range(2, n):
        mult = 0.5 if state[t - 1] < 0.5 else 2.0
        y[t] = 0.5 * y[t - 1] + mult * shock[t - 1] + rng.normal(0.0, 0.3)
    df = pd.DataFrame({"t": np.arange(n), "y": y, "shock": shock, "state": state})
    irf = local_projections(df, outcome="y", shock_col="shock", time_col="t", max_horizon=3, cumulative=False)
    assert len(irf) == 4
    assert irf[1]["coef"] > 0.8

    sd = state_dependent_lp(df, outcome="y", shock_col="shock", state_col="state", time_col="t", max_horizon=2, cumulative=False)
    h1 = next(r for r in sd if r["h"] == 1)
    assert h1["state1_coef"] > h1["state0_coef"] + 0.8
    assert h1["diff_pvalue"] < 0.01
