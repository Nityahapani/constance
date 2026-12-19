import numpy as np
import pandas as pd

from constance.counterfactual import simulate_shift


def test_simulate_shift_flags_confounded_sign_disagreement():
    rng = np.random.default_rng(503)
    rows = []
    for env, u_shift in [("a", 0.0), ("b", 1.5), ("c", -1.5)]:
        x_w = rng.normal(0.0, 1.5, size=120)
        x = u_shift + x_w
        y = 1.2 * x_w - 0.8 * u_shift + rng.normal(0.0, 0.2, size=120)
        for xi, yi in zip(x, y):
            rows.append({"env": env, "x": xi, "y": yi})
    df = pd.DataFrame(rows)
    res = simulate_shift(
        df,
        target="y",
        predictors=["x"],
        env_col="env",
        shocks={"x": 2.0},
        gamma=25.0,
        alpha=0.10,
        use_icp=True,
    )
    assert res["pooled_ols"]["shocked_interval"][0] < res["pooled_ols"]["shocked_interval"][1]
    assert res["anchor"]["shocked_interval"][0] < res["anchor"]["shocked_interval"][1]
    assert res["sign_disagreement"] is True
    assert res["icp"] is not None


def test_simulate_shift_matches_target_env():
    rng = np.random.default_rng(509)
    rows = []
    for env, mu_x in [("low", 1.0), ("high", 5.0)]:
        x = rng.normal(mu_x, 0.8, size=80)
        y = 2.0 + 1.5 * x + rng.normal(0.0, 0.3, size=80)
        for xi, yi in zip(x, y):
            rows.append({"env": env, "x": xi, "y": yi})
    df = pd.DataFrame(rows)
    res = simulate_shift(df, target="y", predictors=["x"], env_col="env", shocks={"x": 1.0}, target_env="high")
    assert res["baseline_env"] == "high"
    assert abs(res["pooled_ols"]["delta"] - 1.5) < 0.2
    assert abs(res["anchor"]["delta"] - 1.5) < 0.2
