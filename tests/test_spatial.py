import numpy as np
import pandas as pd

from constance.spatial import build_group_leaveout_mean, collinearity_diagnostics, pesaran_cd_test


def test_pesaran_cd_detects_common_factor():
    rng = np.random.default_rng(1)
    t_vals = np.arange(30)
    common = rng.normal(0.0, 2.0, size=30)
    rows_dep, rows_ind = [], []
    for e in range(10):
        x = rng.normal(0.0, 1.0, size=30)
        y_dep = 1.0 * x + common + rng.normal(0.0, 0.4, size=30)
        y_ind = 1.0 * x + rng.normal(0.0, 0.6, size=30)
        for ti, xi, yd, yi in zip(t_vals, x, y_dep, y_ind):
            rows_dep.append({"ent": f"e{e}", "t": ti, "x": xi, "y": yd})
            rows_ind.append({"ent": f"e{e}", "t": ti, "x": xi, "y": yi})
    dep = pesaran_cd_test(pd.DataFrame(rows_dep), target="y", predictors=["x"], entity_col="ent", time_col="t")
    ind = pesaran_cd_test(pd.DataFrame(rows_ind), target="y", predictors=["x"], entity_col="ent", time_col="t")
    assert dep["dependent_5pct"] is True and dep["avg_abs_corr"] > 0.6
    assert ind["avg_abs_corr"] < 0.3


def test_collinearity_and_leaveout_mean():
    rng = np.random.default_rng(2)
    x1 = rng.normal(size=100)
    x2 = 0.99 * x1 + rng.normal(scale=0.05, size=100)
    df = pd.DataFrame({"x1": x1, "x2": x2, "grp": ["a"] * 50 + ["b"] * 50, "t": list(range(50)) * 2})
    diag = collinearity_diagnostics(df, ["x1", "x2"])
    assert diag["high_collinearity"] is True
    assert diag["vif"]["x1"] > 20.0

    small = pd.DataFrame({"g": ["a", "a", "a"], "t": [1, 1, 1], "v": [1.0, 2.0, 6.0]})
    pm = build_group_leaveout_mean(small, "v", "g", "t")
    assert np.allclose(pm.to_numpy(), [4.0, 3.5, 1.5])
