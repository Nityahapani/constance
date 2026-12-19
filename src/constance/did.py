from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from constance.panel import fit_panel_fe


def event_study(
    df: pd.DataFrame,
    outcome: str,
    unit_col: str,
    time_col: str,
    cohort_col: str,
    controls: list[str] | None = None,
    min_lead: int = -4,
    max_lag: int = 4,
    ref_period: int = -1,
) -> dict[str, Any]:
    """Two-way FE event study around each unit's first treatment period."""
    ctrls = list(controls or [])
    cols = list(dict.fromkeys([outcome, unit_col, time_col, cohort_col] + ctrls))
    work = df[cols].dropna(subset=[outcome, unit_col, time_col] + ctrls).copy()
    treated = work[cohort_col].notna()
    rel = np.where(treated, work[time_col] - work[cohort_col], np.nan)
    work["_rel"] = rel

    event_ks = [k for k in range(min_lead, max_lag + 1) if k != ref_period]
    ev_names: list[str] = []
    for k in event_ks:
        cname = f"ev_{k:+d}"
        if k == min_lead:
            mask = treated & (work["_rel"] <= k)
        elif k == max_lag:
            mask = treated & (work["_rel"] >= k)
        else:
            mask = treated & (np.abs(work["_rel"] - k) < 1e-9)
        work[cname] = mask.astype(float)
        ev_names.append(cname)

    res = fit_panel_fe(
        work,
        target=outcome,
        predictors=ev_names + ctrls,
        entity_col=unit_col,
        time_col=time_col,
        twoway=True,
        cluster="entity",
    )

    coefs = {name: float(res.coef[i]) for i, name in enumerate(res.names)}
    ses = {name: float(res.se[i]) for i, name in enumerate(res.names)}
    pvals = {name: float(res.pvalue[i]) for i, name in enumerate(res.names)}

    series = []
    for k in range(min_lead, max_lag + 1):
        if k == ref_period:
            series.append({"k": k, "coef": 0.0, "se": 0.0, "ci_low": 0.0, "ci_high": 0.0, "pvalue": 1.0, "reference": True})
        else:
            cname = f"ev_{k:+d}"
            c, s = coefs[cname], ses[cname]
            series.append({
                "k": k,
                "coef": round(c, 5),
                "se": round(s, 5),
                "ci_low": round(c - 1.96 * s, 5),
                "ci_high": round(c + 1.96 * s, 5),
                "pvalue": round(pvals[cname], 6),
                "reference": False,
            })

    pre_idx = [i for i, k in enumerate(event_ks) if k < ref_period]
    pre_stat, pre_p = 0.0, 1.0
    if pre_idx:
        b_pre = np.array([res.coef[i] for i in pre_idx], dtype=float)
        se_pre = np.array([res.se[i] for i in pre_idx], dtype=float)
        z_pre = np.where(se_pre > 1e-12, b_pre / se_pre, 0.0)
        pre_stat = float(np.sum(z_pre ** 2))
        pre_p = float(stats.chi2.sf(pre_stat, df=len(pre_idx)))

    return {
        "n_obs": res.n_obs,
        "n_entities": res.n_entities,
        "n_times": res.n_times,
        "ref_period": ref_period,
        "pretrend_chi2": round(pre_stat, 4),
        "pretrend_pvalue": round(pre_p, 6),
        "events": series,
    }


def callaway_santanna(
    df: pd.DataFrame,
    outcome: str,
    unit_col: str,
    time_col: str,
    cohort_col: str,
    control_group: str = "not_yet_treated",
    min_group_size: int = 2,
    n_boot: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Staggered DID group-time ATT(g, t) estimator with multiplier-free unit bootstrap SEs."""
    work = df[[outcome, unit_col, time_col, cohort_col]].dropna(subset=[outcome, unit_col, time_col]).copy()
    piv = work.pivot_table(index=unit_col, columns=time_col, values=outcome, aggfunc="mean")
    cohorts = work.groupby(unit_col)[cohort_col].first().reindex(piv.index)
    times = sorted(float(c) for c in piv.columns)
    time_map = {float(c): c for c in piv.columns}
    treated_cohorts = sorted(float(g) for g in cohorts.dropna().unique())

    rng = np.random.default_rng(seed)
    gt_rows: list[dict[str, Any]] = []

    for g in treated_cohorts:
        g_units = cohorts[cohorts == g].index
        if len(g_units) < min_group_size:
            continue
        base_candidates = [t for t in times if t < g]
        if not base_candidates:
            continue
        for t in times:
            base_t = max(base_candidates) if t >= g else t - 1.0
            if base_t not in time_map or t == base_t:
                continue
            if control_group == "never_treated":
                ctrl_units = cohorts[cohorts.isna()].index
            else:
                ctrl_units = cohorts[cohorts.isna() | (cohorts > max(g, t))].index
            if len(ctrl_units) < min_group_size:
                continue

            d_tr = (piv.loc[g_units, time_map[t]] - piv.loc[g_units, time_map[base_t]]).dropna().to_numpy(dtype=float)
            d_co = (piv.loc[ctrl_units, time_map[t]] - piv.loc[ctrl_units, time_map[base_t]]).dropna().to_numpy(dtype=float)
            if len(d_tr) < min_group_size or len(d_co) < min_group_size:
                continue

            att = float(np.mean(d_tr) - np.mean(d_co))
            se_boot = 0.0
            if n_boot > 0:
                b_vals = np.empty(n_boot, dtype=float)
                for b in range(n_boot):
                    itr = rng.integers(0, len(d_tr), size=len(d_tr))
                    ico = rng.integers(0, len(d_co), size=len(d_co))
                    b_vals[b] = float(np.mean(d_tr[itr]) - np.mean(d_co[ico]))
                se_boot = float(np.std(b_vals, ddof=1))
            else:
                se_boot = float(np.sqrt(np.var(d_tr, ddof=1) / len(d_tr) + np.var(d_co, ddof=1) / len(d_co)))

            z = att / se_boot if se_boot > 1e-12 else 0.0
            p = float(2.0 * stats.norm.sf(abs(z)))
            gt_rows.append({
                "cohort": g,
                "time": t,
                "event_time": int(round(t - g)),
                "att": round(att, 5),
                "se": round(se_boot, 5),
                "pvalue": round(p, 6),
                "n_treated": int(len(d_tr)),
                "n_control": int(len(d_co)),
            })

    if not gt_rows:
        return {"overall_att": None, "overall_se": None, "group_time": [], "event_study": []}

    gt_df = pd.DataFrame(gt_rows)
    ev_rows = []
    for e, grp in gt_df.groupby("event_time"):
        w = grp["n_treated"].to_numpy(dtype=float)
        w = w / w.sum()
        est = float(np.sum(w * grp["att"].to_numpy(dtype=float)))
        se_e = float(np.sqrt(np.sum((w ** 2) * (grp["se"].to_numpy(dtype=float) ** 2))))
        ev_rows.append({
            "event_time": int(e),
            "att": round(est, 5),
            "se": round(se_e, 5),
            "ci_low": round(est - 1.96 * se_e, 5),
            "ci_high": round(est + 1.96 * se_e, 5),
        })

    post = gt_df[gt_df["event_time"] >= 0]
    if len(post):
        w = post["n_treated"].to_numpy(dtype=float)
        w = w / w.sum()
        overall_att = float(np.sum(w * post["att"].to_numpy(dtype=float)))
        overall_se = float(np.sqrt(np.sum((w ** 2) * (post["se"].to_numpy(dtype=float) ** 2))))
    else:
        overall_att, overall_se = 0.0, 0.0

    pre = gt_df[gt_df["event_time"] < 0]
    pre_max_abs = float(pre["att"].abs().max()) if len(pre) else 0.0
    return {
        "control_group": control_group,
        "overall_att": round(overall_att, 5),
        "overall_se": round(overall_se, 5),
        "overall_pvalue": round(float(2.0 * stats.norm.sf(abs(overall_att / overall_se))) if overall_se > 1e-12 else 1.0, 6),
        "pre_max_abs_att": round(pre_max_abs, 5),
        "n_group_times": len(gt_rows),
        "group_time": gt_rows,
        "event_study": ev_rows,
    }
