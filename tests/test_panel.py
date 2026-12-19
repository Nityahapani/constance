import numpy as np
import pandas as pd

from constance.invariance import anchor_regression, nonlinear_icp, select_anchor_gamma
from constance.panel import fit_2sls, fit_panel_fe, wild_cluster_bootstrap


def test_panel_fe_oneway_twoway_and_ses():
    rng = np.random.default_rng(601)
    n_e, n_t = 30, 12
    e_ids = np.repeat(np.arange(n_e), n_t)
    t_ids = np.tile(np.arange(n_t), n_e)
    e_fe = rng.normal(0.0, 2.0, size=n_e)
    t_fe = rng.normal(0.0, 1.5, size=n_t)
    x = rng.normal(0.0, 1.0, size=n_e * n_t) + 0.5 * e_fe[e_ids] + 0.4 * t_fe[t_ids]
    y = 1.8 * x + e_fe[e_ids] + t_fe[t_ids] + rng.normal(0.0, 0.4, size=n_e * n_t)
    df = pd.DataFrame({"entity": e_ids, "year": t_ids, "x": x, "y": y})

    r1 = fit_panel_fe(df, "y", ["x"], entity_col="entity", time_col="year", twoway=False, cluster="entity")
    r2 = fit_panel_fe(df, "y", ["x"], entity_col="entity", time_col="year", twoway=True, cluster="twoway")
    dk = fit_panel_fe(df, "y", ["x"], entity_col="entity", time_col="year", twoway=True, cluster="driscoll_kraay")
    assert abs(r2.coef[0] - 1.8) < 0.08
    # Two-way FE removes the omitted time-effect bias present in one-way FE
    assert abs(r2.coef[0] - 1.8) < abs(r1.coef[0] - 1.8)
    assert r2.se[0] > 0 and dk.se[0] > 0 and r1.se[0] > 0
    assert r2.within_r2 > 0.90


def test_fit_2sls_matches_large_gamma_anchor():
    rng = np.random.default_rng(607)
    n_env = 120
    envs = np.repeat([0, 1, 2], n_env)
    z1 = np.where(envs == 0, -2.0, np.where(envs == 1, 0.0, 2.0))
    z2 = np.where(envs == 2, 1.5, -0.5)
    u = rng.normal(0.0, 0.8, size=3 * n_env)
    x = 1.3 * z1 + 0.4 * z2 + u + rng.normal(0.0, 0.4, size=3 * n_env)
    y = 1.0 + 1.5 * x + 1.2 * u + rng.normal(0.0, 0.2, size=3 * n_env)

    tsls = fit_2sls(x, np.column_stack([z1, z2]), y, names_endog=["x"])
    ar_hi = anchor_regression(x, y, envs, gamma=1e5, names=["x"])
    assert abs(tsls.coef[1] - 1.5) < 0.12
    assert abs(tsls.coef[1] - ar_hi.coef[0]) < 0.05
    assert tsls.first_stage_f["x"] > 50.0
    assert tsls.sargan_stat is not None and tsls.sargan_df == 1


def test_wild_cluster_bootstrap_small_g():
    rng = np.random.default_rng(613)
    clusters = np.repeat(np.arange(6), 40)
    x = rng.normal(size=240)
    y = 1.5 * x + rng.normal(0.0, 0.5, size=240)
    res_sig = wild_cluster_bootstrap(x, y, clusters, n_boot=199, seed=1)
    assert res_sig["pvalue"][0] < 0.05

    y_null = rng.normal(0.0, 1.0, size=240)
    res_null = wild_cluster_bootstrap(x, y_null, clusters, n_boot=199, seed=2)
    assert res_null["pvalue"][0] > 0.05


def test_nonlinear_icp_and_anchor_cv():
    rng = np.random.default_rng(617)
    n_env = 120
    envs = np.repeat([0, 1, 2], n_env)
    x = rng.normal(np.where(envs == 1, 1.5, np.where(envs == 2, -1.5, 0.0)), 1.0)
    z = rng.normal(0.0, 1.0, size=3 * n_env)
    y = 0.8 * x ** 2 + rng.normal(0.0, 0.3, size=3 * n_env)

    res = nonlinear_icp(np.column_stack([x, z]), y, envs, names=["x", "z"], degree=2, alpha=0.05)
    assert res.status == "identified"
    assert res.estimate == ["x"]

    cv = select_anchor_gamma(np.column_stack([x, z]), y, envs, names=["x", "z"])
    assert len(cv["cv_curve"]) >= 5
    assert cv["best_gamma"] in [c["gamma"] for c in cv["cv_curve"]]
