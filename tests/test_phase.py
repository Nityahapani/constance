import numpy as np
import pandas as pd

from constance.phase import phase_diagram, rolling_slope


def test_phase_diagram_detects_regime_flip():
    rng = np.random.default_rng(401)
    r = rng.normal(0.0, 2.0, size=300)
    x = rng.normal(0.0, 1.0, size=300)
    y = np.where(r < 0.0, 1.2 * x, -1.2 * x) + rng.normal(0.0, 0.25, size=300)
    df = pd.DataFrame({"y": y, "x": x, "r": r})
    res = phase_diagram(df, target="y", predictor="x", regime_col="r", n_bins=4, expected_sign=1)
    statuses = [c["status"] for c in res["cells"]]
    assert "flipped" in statuses
    assert len(res["cells"]) == 4


def test_phase_diagram_when_regime_equals_predictor():
    rng = np.random.default_rng(409)
    x = rng.uniform(0.0, 10.0, size=250)
    y = np.where(x < 5.0, 1.0 * x, 5.0 - 1.0 * (x - 5.0)) + rng.normal(0.0, 0.2, size=250)
    df = pd.DataFrame({"y": y, "x": x})
    res = phase_diagram(df, target="y", predictor="x", regime_col="x", n_bins=4)
    assert len(res["cells"]) == 4


def test_rolling_slope_tracks_shift():
    rng = np.random.default_rng(419)
    years = np.repeat(np.arange(2000, 2020), 20)
    x = rng.normal(0.0, 1.0, size=years.size)
    y = np.where(years < 2010, 1.5 * x, -1.0 * x) + rng.normal(0.0, 0.2, size=years.size)
    df = pd.DataFrame({"year": years, "x": x, "y": y})
    roll = rolling_slope(df, target="y", predictor="x", time_col="year", window=6)
    assert roll[0]["coef"] > 1.0
    assert roll[-1]["coef"] < -0.5
