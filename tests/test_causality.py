import numpy as np
import pandas as pd

from constance.causality import granger_network, granger_test, invariant_pc_skeleton


def test_granger_detects_direction():
    rng = np.random.default_rng(3)
    n = 220
    x = rng.normal(0.0, 1.0, size=n)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = 0.4 * y[t - 1] + 0.9 * x[t - 1] + rng.normal(0.0, 0.3)
    df = pd.DataFrame({"t": np.arange(n), "x": x, "y": y})
    xy = granger_test(df, cause="x", effect="y", time_col="t", max_lag=3)
    yx = granger_test(df, cause="y", effect="x", time_col="t", max_lag=3)
    assert xy["significant_5pct"] is True and xy["pvalue"] < 1e-6
    assert yx["pvalue"] > 0.05

    net = granger_network(df, variables=["x", "y"], time_col="t", max_lag=3)
    assert net["n_edges"] >= 1
    assert net["edges"][0]["cause"] == "x" and net["edges"][0]["effect"] == "y"


def test_invariant_pc_skeleton_separates_true_vs_noise():
    rng = np.random.default_rng(5)
    rows = []
    for env in ("e1", "e2", "e3"):
        a = rng.normal(0.0, 1.0, size=180)
        b = 0.9 * a + rng.normal(0.0, 0.4, size=180)
        c = rng.normal(0.0, 1.0, size=180)
        for ai, bi, ci in zip(a, b, c):
            rows.append({"env": env, "a": ai, "b": bi, "c": ci})
    df = pd.DataFrame(rows)
    sk = invariant_pc_skeleton(df, variables=["a", "b", "c"], env_col="env", alpha=0.01)
    ab = next(e for e in sk["edges"] if {e["a"], e["b"]} == {"a", "b"})
    assert ab["invariant"] is True and ab["env_freq"] == 1.0
    assert all({e["a"], e["b"]} != {"a", "c"} for e in sk["edges"] if e["invariant"])
