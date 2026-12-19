import numpy as np
import pandas as pd

from constance.autolaw import check_scale_invariance, discover_laws


def test_discover_laws_recovers_invariant_terms():
    rng = np.random.default_rng(211)
    rows = []
    for env, mu1, noise_flip in [("a", -1.0, 1.0), ("b", 1.5, 1.0), ("c", 0.0, -1.0), ("d", 3.0, -1.0)]:
        x1 = rng.normal(mu1, 1.2, size=100)
        x2 = rng.normal(0.0, 1.0, size=100)
        y = 0.4 + 1.6 * x1 - 0.9 * x2 + rng.normal(0.0, 0.25, size=100)
        spurious = noise_flip * y + rng.normal(0.0, 0.4, size=100)
        for a, b, s, yi in zip(x1, x2, spurious, y):
            rows.append({"env": env, "x1": a, "x2": b, "spurious": s, "y": yi})
    df = pd.DataFrame(rows)
    res = discover_laws(
        df,
        target="y",
        predictors=["x1", "x2", "spurious"],
        env_col="env",
        holdout_envs=["d"],
        max_terms=2,
        env_var_penalty=1.0,
        worst_env_penalty=1.0,
    )
    assert set(res["best"].terms) == {"x1", "x2"}
    assert res["best"].holdout_r2 is not None and res["best"].holdout_r2 > 0.95
    assert len(res["pareto"]) >= 1


def test_check_scale_invariance():
    rng = np.random.default_rng(223)
    df = pd.DataFrame({"x": rng.normal(size=80)})
    df["y"] = 2.0 + 3.0 * df["x"] + rng.normal(0.0, 0.2, size=80)
    assert check_scale_invariance(df, target="y", terms=["x"], scale_factor=100.0)
