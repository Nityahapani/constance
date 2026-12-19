import numpy as np
import pandas as pd

from constance.did import callaway_santanna, event_study


def _make_staggered_panel(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(60):
        fe = rng.normal(0.0, 2.0)
        cohort = np.nan if u < 20 else (5.0 if u < 40 else 7.0)
        for t in range(1, 11):
            eff = 0.0
            if not np.isnan(cohort) and t >= cohort:
                eff = 2.5 + 0.5 * (t - cohort)
            y = fe + 0.3 * t + eff + rng.normal(0.0, 0.5)
            rows.append({"unit": f"u{u}", "time": t, "cohort": cohort, "y": y})
    return pd.DataFrame(rows)


def test_event_study_pretrend_and_post_jump():
    df = _make_staggered_panel(seed=7)
    res = event_study(df, outcome="y", unit_col="unit", time_col="time", cohort_col="cohort", min_lead=-3, max_lag=3)
    by_k = {e["k"]: e for e in res["events"]}
    assert res["pretrend_pvalue"] > 0.05
    assert abs(by_k[-2]["coef"]) < 0.4
    assert 2.0 < by_k[0]["coef"] < 3.0
    assert 3.0 < by_k[2]["coef"] < 4.0


def test_callaway_santanna_recovers_att():
    df = _make_staggered_panel(seed=11)
    cs = callaway_santanna(df, outcome="y", unit_col="unit", time_col="time", cohort_col="cohort", n_boot=80, seed=11)
    assert cs["overall_att"] is not None
    assert 2.8 < cs["overall_att"] < 4.2
    assert cs["pre_max_abs_att"] < 0.6
    assert cs["overall_pvalue"] < 0.001
