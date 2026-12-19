import numpy as np

from constance.conformal import (
    conformal_coverage_report,
    env_weighted_conformal_interval,
    split_conformal_interval,
)


def test_split_conformal_coverage():
    rng = np.random.default_rng(307)
    cal = rng.normal(0.0, 1.0, size=400)
    test_y = rng.normal(0.0, 1.0, size=400)
    pred = np.zeros_like(test_y)
    iv = split_conformal_interval(cal, pred, alpha=0.10)
    rep = conformal_coverage_report(test_y, iv)
    assert 0.85 <= rep["empirical_coverage"] <= 0.96
    assert rep["mean_width"] > 0


def test_env_weighted_conformal():
    rng = np.random.default_rng(311)
    n_env = 120
    envs = np.repeat(["lo", "hi"], n_env)
    X_cal = np.where(envs == "lo", rng.normal(-2.0, 0.5, size=2 * n_env), rng.normal(2.0, 0.5, size=2 * n_env))[:, None]
    resid_cal = np.where(envs == "lo", rng.normal(0.0, 0.3, size=2 * n_env), rng.normal(0.0, 1.5, size=2 * n_env))
    X_test = np.array([[-2.0], [2.0]])
    pred = np.zeros(2)
    iv = env_weighted_conformal_interval(X_cal, resid_cal, envs, X_test, pred, alpha=0.10)
    assert iv.q_hat[1] > iv.q_hat[0]
    rep = conformal_coverage_report(np.array([0.1, 0.2]), iv, envs=np.array(["lo", "hi"]))
    assert set(rep["by_env"]) == {"lo", "hi"}
