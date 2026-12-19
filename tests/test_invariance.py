import numpy as np
import pandas as pd

from constance.invariance import anchor_regression, audit_law, icp
from constance.ols import fit_ols


def test_icp_identifies_direct_parent():
    rng = np.random.default_rng(101)
    n_env = 150
    envs = np.repeat([0, 1, 2], n_env)
    a = rng.normal(0.0, 0.5, size=3 * n_env) + np.where(envs == 1, 3.0, 0.0)
    b = 1.2 * a + rng.normal(0.0, 0.3, size=3 * n_env) + np.where(envs == 2, -3.5, 0.0)
    y = 1.5 * b + rng.normal(0.0, 0.3, size=3 * n_env)
    res = icp(np.column_stack([a, b]), y, envs, names=["a", "b"], alpha=0.05)
    assert res.status == "identified"
    assert res.estimate == ["b"]


def test_icp_demean_handles_level_jump():
    rng = np.random.default_rng(103)
    n_env = 150
    envs = np.repeat(["e0", "e1", "e2"], n_env)
    sd = np.where(envs == "e0", 1.0, np.where(envs == "e1", 2.5, 1.6))
    jump = np.where(envs == "e0", 0.0, np.where(envs == "e1", 4.0, -3.0))
    x = rng.normal(0.0, sd)
    y = jump + 0.8 * x + rng.normal(0.0, 0.25, size=3 * n_env)

    pooled_icp = icp(x, y, envs, names=["x"], demean_env=False)
    within_icp = icp(x, y, envs, names=["x"], demean_env=True)
    assert pooled_icp.status == "rejected"
    assert within_icp.status == "identified"
    assert within_icp.estimate == ["x"]


def test_anchor_regression_gamma_limits():
    rng = np.random.default_rng(107)
    n_env = 100
    envs = np.repeat([0, 1, 2], n_env)
    shift = np.where(envs == 0, -2.0, np.where(envs == 1, 0.0, 2.5))
    u = rng.normal(0.0, 0.8, size=3 * n_env)
    x = shift + u + rng.normal(0.0, 0.5, size=3 * n_env)
    y = 1.0 + 1.5 * x + 1.2 * u + rng.normal(0.0, 0.2, size=3 * n_env)

    ols = fit_ols(x, y, names=["x"])
    ar1 = anchor_regression(x, y, envs, gamma=1.0, names=["x"])
    assert np.isclose(ar1.coef[0], ols.coef[1], atol=1e-8)

    ar0 = anchor_regression(x, y, envs, gamma=0.0, names=["x"])
    x_dm = x.copy()
    y_dm = y.copy()
    for e in (0, 1, 2):
        m = envs == e
        x_dm[m] -= np.mean(x_dm[m])
        y_dm[m] -= np.mean(y_dm[m])
    fe = fit_ols(x_dm, y_dm, names=["x"], add_intercept=False)
    assert np.isclose(ar0.coef[0], fe.coef[0], atol=1e-8)

    # Large gamma pulls biased OLS coefficient toward the true causal effect 1.5
    ar_hi = anchor_regression(x, y, envs, gamma=500.0, names=["x"])
    assert abs(ar_hi.coef[0] - 1.5) < abs(ols.coef[1] - 1.5)


def test_audit_law_invariant_and_unidentified():
    rng = np.random.default_rng(109)
    rows = []
    for env, mu in [("a", 0.0), ("b", 2.0), ("c", -2.0)]:
        x = rng.normal(mu, 1.0, size=100)
        z = rng.normal(0.0, 1.0, size=100)
        y = 0.5 + 1.3 * x + rng.normal(0.0, 0.3, size=100)
        for xi, zi, yi in zip(x, z, y):
            rows.append({"env": env, "x": xi, "z": zi, "y": yi})
    df = pd.DataFrame(rows)
    res = audit_law(df, target="y", predictors=["x", "z"], env_col="env", expected_signs={"x": 1})
    assert res.verdict == "invariant"
    assert res.icp is not None and res.icp.estimate == ["x"]
