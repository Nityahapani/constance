import numpy as np

from constance.coint import adf_test, engle_granger_coint


def test_adf_distinguishes_stationary_vs_random_walk():
    rng = np.random.default_rng(1)
    wn = rng.normal(0.0, 1.0, size=250)
    rw = np.cumsum(rng.normal(0.0, 1.0, size=250))
    assert adf_test(wn)["stationary_5pct"] is True
    assert adf_test(rw)["stationary_5pct"] is False


def test_engle_granger_detects_cointegration():
    rng = np.random.default_rng(4)
    x = np.cumsum(rng.normal(0.0, 1.0, size=250))
    y_coint = 2.0 * x + rng.normal(0.0, 0.5, size=250)
    y_indep = np.cumsum(rng.normal(0.0, 1.0, size=250))
    assert engle_granger_coint(y_coint, x)["cointegrated_5pct"] is True
    assert engle_granger_coint(y_indep, x)["cointegrated_5pct"] is False
