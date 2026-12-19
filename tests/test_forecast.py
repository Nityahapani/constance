import numpy as np

from constance.forecast import conformal_calibration_curve, diebold_mariano_test


def test_diebold_mariano_detects_better_model():
    rng = np.random.default_rng(8)
    y = rng.normal(0.0, 2.0, size=200)
    pred_good = y + rng.normal(0.0, 0.3, size=200)
    pred_bad = y + rng.normal(0.0, 1.5, size=200)
    res = diebold_mariano_test(y, pred_good, pred_bad, h=1, loss="mse")
    assert res["better"] == "a"
    assert res["pvalue"] < 1e-6


def test_conformal_calibration_curve():
    rng = np.random.default_rng(9)
    tr_res = rng.normal(0.0, 1.0, size=500)
    pred = rng.normal(0.0, 2.0, size=400)
    y = pred + rng.normal(0.0, 1.0, size=400)
    curve = conformal_calibration_curve(tr_res, y, pred)
    assert len(curve) == 5
    for row in curve:
        assert abs(row["gap"]) < 0.08
        assert row["winkler"] > 0
