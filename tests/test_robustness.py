import numpy as np
import pandas as pd

from constance.robustness import benjamini_hochberg, holm_bonferroni, jackknife_env_sensitivity, spec_curve


def test_fdr_and_holm_adjustments():
    ps = [0.001, 0.02, 0.04, 0.50]
    bh = benjamini_hochberg(ps)
    holm = holm_bonferroni(ps)
    assert bh[0] <= 0.005
    assert bh[-1] == 0.5
    assert all(h >= b - 1e-6 for h, b in zip(holm, bh))


def test_jackknife_and_spec_curve():
    rng = np.random.default_rng(1)
    rows = []
    for env, slope in [("a", 1.0), ("b", 1.05), ("c", -3.0)]:
        x = rng.normal(0.0, 1.0, size=80)
        z = rng.normal(0.0, 1.0, size=80)
        y = slope * x + 0.3 * z + rng.normal(0.0, 0.4, size=80)
        for t, (xi, zi, yi) in enumerate(zip(x, z, y)):
            rows.append({"env": env, "t": t, "x": xi, "z": zi, "y": yi})
    df = pd.DataFrame(rows)
    jk = jackknife_env_sensitivity(df, target="y", predictors=["x", "z"], env_col="env")
    assert jk["most_influential_env"] == "c"
    assert jk["n_flips"] == 1

    sc = spec_curve(df, target="y", focus="x", env_col="env", controls=["z"], time_col="t")
    assert sc["n_specs"] >= 6
    assert sc["min_coef"] <= sc["median_coef"] <= sc["max_coef"]
