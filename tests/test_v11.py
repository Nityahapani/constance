from __future__ import annotations

import numpy as np
import pandas as pd

from constance.did import event_study, honest_did_bounds, sun_abraham
from constance.invariance import icp_robust
from constance.panel import fit_cce
from constance.revisions import compare_snapshots, revision_audit, revision_summary


def test_fit_cce_recovers_slope_under_common_factor() -> None:
    rng = np.random.default_rng(7)
    rows = []
    n_e, n_t = 18, 24
    factors = rng.normal(0.0, 1.5, size=n_t)
    loadings = rng.uniform(0.5, 2.0, size=n_e)
    for i in range(n_e):
        fe = rng.normal(0.0, 1.0)
        for t in range(n_t):
            x = 0.8 * loadings[i] * factors[t] + rng.normal(0.0, 0.8)
            y = fe + 1.5 * x + loadings[i] * factors[t] + rng.normal(0.0, 0.4)
            rows.append({"unit": i, "t": t, "x": x, "y": y})
    res = fit_cce(pd.DataFrame(rows), target="y", predictors=["x"], entity_col="unit", time_col="t")
    assert abs(res["coef"][0] - 1.5) < 0.25


def test_sun_abraham_and_honest_did() -> None:
    rng = np.random.default_rng(11)
    rows = []
    for u in range(40):
        cohort = np.nan if u < 20 else (5 if u < 30 else 7)
        fe = rng.normal(0.0, 1.0)
        for t in range(1, 12):
            tau = 0.0 if np.isnan(cohort) or t < cohort else -2.0
            y = fe + 0.1 * t + tau + rng.normal(0.0, 0.35)
            rows.append({"unit": u, "t": t, "cohort": cohort, "y": y})
    df = pd.DataFrame(rows)
    es = event_study(df, "y", "unit", "t", "cohort", min_lead=-3, max_lag=3)
    sa = sun_abraham(df, "y", "unit", "t", "cohort", min_lead=-3, max_lag=3)
    hd = honest_did_bounds(es, post_horizon=-1)
    assert sa["overall_att"] is not None and abs(sa["overall_att"] + 2.0) < 0.4
    assert hd["breakdown_m_exact"] is not None and hd["breakdown_m_exact"] > 1.0


def test_icp_robust_identifies_true_parent() -> None:
    rng = np.random.default_rng(21)
    n_env = 80
    Xs, ys, envs = [], [], []
    for e, (shift, child_mult) in enumerate([(0.0, 1.0), (2.5, -1.0), (-2.0, 0.5)]):
        x1 = rng.normal(shift, 1.2, size=n_env)
        y = 1.4 * x1 + rng.normal(0.0, 0.4, size=n_env)
        x_sp = 0.8 * y + child_mult * rng.normal(1.0, 0.5, size=n_env)
        Xs.append(np.column_stack([x1, x_sp]))
        ys.append(y)
        envs.append(np.full(n_env, e))
    res = icp_robust(np.vstack(Xs), np.concatenate(ys), np.concatenate(envs), names=["x1", "x_sp"], n_boot=60)
    assert res.status == "identified"
    assert res.estimate == ["x1"]


def test_revisions_summary_audit_and_drift() -> None:
    rng = np.random.default_rng(3)
    n = 120
    x_true = rng.normal(2.0, 1.5, size=n)
    noise = rng.normal(0.0, 0.6, size=n)
    x_first = x_true + noise
    y_final = 1.0 + 0.8 * x_true + rng.normal(0.0, 0.3, size=n)
    y_first = y_final + rng.normal(-0.2, 0.4, size=n)
    summ = revision_summary(x_first, x_true, name="test_x")
    assert summ["mankiw_shapiro_type"] == "noise"
    df = pd.DataFrame({"xf": x_first, "xl": x_true, "yf": y_first, "yl": y_final})
    aud = revision_audit(df, "yf", ["xf"], target_final="yl", predictors_final=["xl"], name="rev_test")
    assert aud["n_first"] == n and aud["predictors"][0]["coef_final"] > aud["predictors"][0]["coef_first"]
    drift = compare_snapshots(df.iloc[:80], df.iloc[40:].assign(xl=lambda d: d["xl"] + 2.0))
    assert drift["n_flagged"] >= 1
