import numpy as np
import pandas as pd

from constance.autolaw import add_time_transforms, check_scale_invariance, check_unit_tags, discover_laws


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


def test_hinge_discovery_and_bootstrap_stability():
    rng = np.random.default_rng(229)
    rows = []
    for env in ("a", "b", "c", "d"):
        x = rng.normal(0.0, 2.0, size=100)
        noise = rng.normal(0.0, 1.0, size=100)
        y = 0.5 + 0.2 * x + 1.8 * np.maximum(0.0, x - 0.0) + rng.normal(0.0, 0.25, size=100)
        for xi, ni, yi in zip(x, noise, y):
            rows.append({"env": env, "x": xi, "noise": ni, "y": yi})
    df = pd.DataFrame(rows)
    res = discover_laws(
        df,
        target="y",
        predictors=["x", "noise"],
        env_col="env",
        holdout_envs=["d"],
        max_terms=2,
        include_hinges=True,
        n_bootstrap=10,
        seed=7,
    )
    assert any(t.startswith("hinge(x-") for t in res["best"].terms)
    assert res["best"].holdout_r2 is not None and res["best"].holdout_r2 > 0.90
    assert res["selection_freq"] is not None and max(res["selection_freq"].values()) >= 0.7


def test_add_time_transforms_no_cross_entity_bleed():
    df = pd.DataFrame({"iso": ["A", "A", "B", "B"], "year": [1, 2, 1, 2], "v": [10.0, 12.0, 100.0, 105.0]})
    out, new_cols = add_time_transforms(df, time_col="year", cols=["v"], entity_col="iso", lags=(1,), diffs=True)
    assert new_cols == ["lag1_v", "d_v"]
    assert pd.isna(out.loc[out["iso"] == "B", "lag1_v"].iloc[0])
    assert out.loc[out["iso"] == "B", "d_v"].iloc[1] == 5.0


def test_check_unit_tags():
    u1 = check_unit_tags(["a", "b"], {"a": "pct", "b": "pct"})
    u2 = check_unit_tags(["a", "b"], {"a": "pct", "b": "usd"})
    assert u1["homogeneous"] is True
    assert u2["homogeneous"] is False
