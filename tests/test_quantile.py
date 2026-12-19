import numpy as np
import pandas as pd

from constance.quantile import fit_quantile, quantile_invariance_profile


def test_fit_quantile_recovers_heteroskedastic_slopes():
    rng = np.random.default_rng(9)
    n = 400
    x = rng.uniform(0.0, 4.0, size=n)
    y = 1.0 + 2.0 * x + (0.2 + 0.8 * x) * rng.normal(0.0, 1.0, size=n)
    q10 = fit_quantile(x[:, None], y, tau=0.10, names=["x"], n_boot=0)
    q50 = fit_quantile(x[:, None], y, tau=0.50, names=["x"], n_boot=0)
    q90 = fit_quantile(x[:, None], y, tau=0.90, names=["x"], n_boot=0)
    assert q10["coef"][1] < q50["coef"][1] < q90["coef"][1]
    assert abs(q50["coef"][1] - 2.0) < 0.35


def test_quantile_invariance_flags_tail_instability():
    rng = np.random.default_rng(3)
    rows = []
    for env, tail_slope in [("e1", 0.1), ("e2", 0.3), ("e3", 2.2)]:
        x = rng.uniform(0.0, 3.0, size=120)
        # Median slope stays ~1.0 in every env; upper tail shifts sharply in e3.
        noise = rng.exponential(1.0, size=120) - np.log(2.0)
        y = 1.0 * x + tail_slope * x * noise
        for xi, yi in zip(x, y):
            rows.append({"env": env, "x": xi, "y": yi})
    df = pd.DataFrame(rows)
    prof = quantile_invariance_profile(df, target="y", predictors=["x"], env_col="env", n_boot=10)
    assert prof["spread_by_tau"]["0.90"]["std"] > prof["spread_by_tau"]["0.50"]["std"]
    assert prof["tail_instability_ratio"] > 1.5
