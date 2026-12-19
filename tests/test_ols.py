import numpy as np

from constance.ols import chow_test, fit_ols, sup_wald_test


def test_fit_ols_recovers_coefficients():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(300, 2))
    y = 1.5 + 2.0 * X[:, 0] - 0.8 * X[:, 1] + rng.normal(0.0, 0.2, size=300)
    res = fit_ols(X, y, names=["a", "b"], cov_type="hc3")
    assert np.isclose(res.coef[0], 1.5, atol=0.06)
    assert np.isclose(res.coef[1], 2.0, atol=0.06)
    assert np.isclose(res.coef[2], -0.8, atol=0.06)
    assert res.r2 > 0.98
    assert all(s > 0 for s in res.se)


def test_hac_and_rank_deficiency():
    rng = np.random.default_rng(11)
    x = rng.normal(size=200)
    X = np.column_stack([x, 2.0 * x])
    y = 3.0 * x + rng.normal(0.0, 0.5, size=200)
    res = fit_ols(X, y, names=["x1", "x2"], cov_type="hac")
    assert res.rank == 2
    assert np.all(np.isfinite(res.coef))
    assert np.all(np.isfinite(res.se))


def test_chow_and_sup_wald_detect_break():
    rng = np.random.default_rng(19)
    n = 200
    x = rng.normal(0.0, 1.5, size=n)
    y = np.empty(n)
    y[:100] = 1.2 * x[:100] + rng.normal(0.0, 0.3, size=100)
    y[100:] = -1.0 * x[100:] + rng.normal(0.0, 0.3, size=100)

    chow = chow_test(x, y, break_index=100, break_value=100)
    assert chow.pvalue < 1e-10

    sw = sup_wald_test(x, y, time_values=list(range(n)), trim=0.15)
    assert sw.pvalue < 0.01
    assert abs(sw.break_index - 100) <= 5


def test_sup_wald_stationary_null():
    rng = np.random.default_rng(23)
    x = rng.normal(size=200)
    y = 0.5 + 1.1 * x + rng.normal(0.0, 0.5, size=200)
    sw = sup_wald_test(x, y, trim=0.15)
    assert sw.pvalue > 0.05


def test_sup_wald_respects_unique_time_boundaries():
    rng = np.random.default_rng(29)
    times = np.repeat(np.arange(20), 10)
    x = rng.normal(size=200)
    y = np.where(times < 10, 1.0 * x, -1.0 * x) + rng.normal(0.0, 0.3, size=200)
    sw = sup_wald_test(x, y, time_values=times.tolist(), trim=0.15)
    assert sw.break_value == 10
    assert sw.pvalue < 0.01
