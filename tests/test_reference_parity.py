"""Analytical and textbook numerical-parity tests (zero external runtime deps)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from constance.coint import adf_test
from constance.ols import fit_ols
from constance.panel import fit_ccemg, fit_panel_fe
from constance.robustness import benjamini_hochberg, holm_bonferroni
from constance.structural import hamilton_filter, hp_filter


def test_ols_exact_normal_equations_and_hc1() -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    y = np.array([2.1, 3.9, 6.2, 7.8, 10.3, 11.7, 14.1, 16.0])
    res = fit_ols(x.reshape(-1, 1), y, names=["x"], cov_type="ols")
    X = np.column_stack([np.ones_like(x), x])
    beta_ref = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ beta_ref
    s2 = float(resid @ resid) / (len(y) - 2)
    se_ref = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    assert np.allclose(res.coef, beta_ref, rtol=1e-10, atol=1e-10)
    assert np.allclose(res.se, se_ref, rtol=1e-10, atol=1e-10)

    # HC1 sandwich parity: (n / (n - k)) * (X'X)^-1 (X' diag(e^2) X) (X'X)^-1
    res_hc1 = fit_ols(x.reshape(-1, 1), y, names=["x"], cov_type="hc1")
    bread = np.linalg.inv(X.T @ X)
    meat = X.T @ ((resid[:, None] ** 2) * X)
    cov_hc1 = (len(y) / (len(y) - 2)) * bread @ meat @ bread
    assert np.allclose(res_hc1.se, np.sqrt(np.diag(cov_hc1)), rtol=1e-10, atol=1e-10)


def test_hp_filter_first_order_condition_exact() -> None:
    # Exact FOC for HP filter: (I + lambda * K' K) tau = y
    rng = np.random.default_rng(7)
    t = np.arange(40, dtype=float)
    y = 0.2 * t + np.sin(0.5 * t) + rng.normal(0.0, 0.3, size=len(t))
    lamb = 100.0
    out = hp_filter(y, lamb=lamb)
    tau = np.asarray(out["trend"], dtype=float)
    cyc = np.asarray(out["cycle"], dtype=float)
    assert np.allclose(tau + cyc, y, atol=1e-12)
    n = len(y)
    K = np.zeros((n - 2, n), dtype=float)
    for i in range(n - 2):
        K[i, i : i + 3] = [1.0, -2.0, 1.0]
    lhs = (np.eye(n) + lamb * (K.T @ K)) @ tau
    assert np.allclose(lhs, y, rtol=1e-8, atol=1e-8)
    # Linear trend passes through HP filter with zero cycle
    lin = 3.0 + 1.7 * t
    assert np.max(np.abs(hp_filter(lin, lamb=1600.0)["cycle"])) < 1e-10


def test_hamilton_filter_exact_ols_projection() -> None:
    rng = np.random.default_rng(11)
    y = np.cumsum(rng.normal(0.1, 1.0, size=80))
    h, p = 8, 4
    out = hamilton_filter(y, h=h, p=p)
    cyc = np.asarray(out["cycle"], dtype=float)
    trend = np.asarray(out["trend"], dtype=float)
    # Rebuild reference design matrix y_{t+h} ~ 1 + y_t + y_{t-1} + ... + y_{t-p+1}
    rows = []
    targets = []
    for t in range(p - 1, len(y) - h):
        rows.append([1.0] + [y[t - j] for j in range(p)])
        targets.append(y[t + h])
    X = np.asarray(rows)
    yt = np.asarray(targets)
    beta = np.linalg.lstsq(X, yt, rcond=None)[0]
    assert np.allclose(trend, X @ beta, rtol=1e-10, atol=1e-10)
    assert np.allclose(cyc, yt - X @ beta, rtol=1e-10, atol=1e-10)


def test_benjamini_hochberg_and_holm_exact_values() -> None:
    # Classic BH / Holm check on p = [0.01, 0.04, 0.03, 0.20]
    p = [0.01, 0.04, 0.03, 0.20]
    bh = benjamini_hochberg(p)
    assert np.allclose(bh, [0.04, 0.0533333333, 0.0533333333, 0.20], atol=1e-6)
    hl = holm_bonferroni(p)
    assert np.allclose(hl, [0.04, 0.09, 0.09, 0.20], atol=1e-6)


def test_panel_fe_and_ccemg_recover_true_slope() -> None:
    rng = np.random.default_rng(123)
    N, T = 20, 40
    rows = []
    f_t = rng.normal(0.0, 1.5, size=T)
    slopes = rng.normal(2.0, 0.15, size=N)
    for i in range(N):
        alpha_i = rng.normal(0.0, 3.0)
        lam_i = rng.normal(1.0, 0.8)
        x_it = 0.7 * f_t + rng.normal(0.0, 1.0, size=T)
        y_it = alpha_i + slopes[i] * x_it + lam_i * f_t + rng.normal(0.0, 0.2, size=T)
        for t in range(T):
            rows.append({"entity": f"E{i}", "time": t, "y": y_it[t], "x": x_it[t]})
    df = pd.DataFrame(rows)
    fe = fit_panel_fe(df, target="y", predictors=["x"], entity_col="entity", time_col="time")
    ccemg = fit_ccemg(df, target="y", predictors=["x"], entity_col="entity", time_col="time")
    # CCEMG should recover ~2.00 far more accurately than FE (biased by common factor loading)
    assert abs(ccemg["coef"][0] - float(slopes.mean())) < 0.12
    assert abs(fe.coef[0] - float(slopes.mean())) > abs(ccemg["coef"][0] - float(slopes.mean()))
    assert ccemg["n_entities"] == N


def test_adf_rejects_stationary_ar1_not_random_walk() -> None:
    rng = np.random.default_rng(99)
    e = rng.normal(0.0, 1.0, size=250)
    rw = np.cumsum(e)
    stat = np.zeros_like(e)
    for i in range(1, len(e)):
        stat[i] = 0.3 * stat[i - 1] + e[i]
    assert adf_test(stat)["pvalue_approx"] < 0.01
    assert adf_test(rw)["pvalue_approx"] > 0.10
