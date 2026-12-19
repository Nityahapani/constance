import numpy as np
import pandas as pd

from constance.synth import synthetic_control


def test_synthetic_control_recovers_donor_weights_and_effect():
    rng = np.random.default_rng(7)
    t = np.arange(2000, 2020)
    f1 = np.sin((t - 2000) / 3.0) + 0.1 * (t - 2000)
    f2 = np.cos((t - 2000) / 4.0)
    rows = []
    units = {
        "D1": 2.0 + 1.0 * f1 + 0.0 * f2,
        "D2": 2.0 + 0.0 * f1 + 1.0 * f2,
        "D3": 2.0 + 1.5 * f1 - 0.5 * f2,
        "D4": 2.0 - 0.5 * f1 + 1.5 * f2,
        "T": 2.0 + 0.6 * f1 + 0.4 * f2 + np.where(t >= 2012, -3.0, 0.0),
    }
    for u, vals in units.items():
        for yr, v in zip(t, vals + rng.normal(0.0, 0.05, size=len(t))):
            rows.append({"unit": u, "year": yr, "y": v})
    df = pd.DataFrame(rows)
    res = synthetic_control(df, outcome="y", unit_col="unit", time_col="year", treated_unit="T", treat_time=2012, run_placebo=True)
    assert res["pre_rmspe"] < 0.2
    assert -3.5 < res["post_mean_gap"] < -2.5
    assert res["rmspe_ratio"] > 10.0
    assert res["placebo_pvalue"] <= 0.25
