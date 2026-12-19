from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from constance.ols import _solve_ls


def pesaran_cd_test(
    df: pd.DataFrame,
    target: str,
    predictors: list[str],
    entity_col: str,
    time_col: str,
    min_overlap: int = 8,
    max_entities: int = 80,
) -> dict[str, Any]:
    """Pesaran (2004) cross-sectional dependence test on entity-demeaned residuals."""
    cols = list(dict.fromkeys([target, entity_col, time_col] + predictors))
    work = df[cols].dropna().copy()
    if work[entity_col].nunique() < 2 or work[time_col].nunique() < min_overlap:
        return {"cd_stat": 0.0, "pvalue": 1.0, "avg_abs_corr": 0.0, "n_pairs": 0, "dependent_5pct": False}

    # Demean within entity (one-way FE residuals)
    for c in [target] + predictors:
        work[c] = work[c] - work.groupby(entity_col)[c].transform("mean")
    X = work[predictors].to_numpy(dtype=float)
    y = work[target].to_numpy(dtype=float)
    b, _ = _solve_ls(X, y)
    work["_resid"] = y - X @ b

    # Restrict to entities with most time coverage to keep runtime tight on huge panels.
    counts = work.groupby(entity_col)[time_col].nunique().sort_values(ascending=False)
    keep = counts[counts >= min_overlap].head(max_entities).index
    piv = work[work[entity_col].isin(keep)].pivot_table(index=time_col, columns=entity_col, values="_resid", aggfunc="mean")
    ents = list(piv.columns)
    vals = piv.to_numpy(dtype=float)
    m = vals.shape[1]

    cd_terms = []
    abs_corrs = []
    for i in range(m):
        xi = vals[:, i]
        mi = np.isfinite(xi)
        for j in range(i + 1, m):
            xj = vals[:, j]
            both = mi & np.isfinite(xj)
            t_ij = int(np.sum(both))
            if t_ij < min_overlap:
                continue
            a = xi[both] - np.mean(xi[both])
            b_v = xj[both] - np.mean(xj[both])
            denom = float(np.sqrt(max(np.sum(a ** 2) * np.sum(b_v ** 2), 1e-18)))
            rho = float(np.sum(a * b_v) / denom)
            cd_terms.append(np.sqrt(t_ij) * rho)
            abs_corrs.append(abs(rho))

    n_pairs = len(cd_terms)
    if n_pairs == 0:
        return {"cd_stat": 0.0, "pvalue": 1.0, "avg_abs_corr": 0.0, "n_pairs": 0, "dependent_5pct": False}

    cd_stat = float(np.sqrt(2.0 / (m * (m - 1))) * np.sum(cd_terms))
    pval = float(2.0 * stats.norm.sf(abs(cd_stat)))
    return {
        "cd_stat": round(cd_stat, 4),
        "pvalue": round(pval, 6),
        "avg_abs_corr": round(float(np.mean(abs_corrs)), 4),
        "n_entities": m,
        "n_pairs": n_pairs,
        "dependent_5pct": bool(pval < 0.05),
    }


def collinearity_diagnostics(df: pd.DataFrame, predictors: list[str]) -> dict[str, Any]:
    """Variance inflation factors and standardized design condition number."""
    sub = df[predictors].dropna()
    X = sub.to_numpy(dtype=float)
    n, p = X.shape
    mu = np.mean(X, axis=0)
    sd = np.where(np.std(X, axis=0) > 1e-12, np.std(X, axis=0), 1.0)
    Xs = (X - mu) / sd
    cond = float(np.linalg.cond(Xs)) if p >= 1 else 1.0

    vifs: dict[str, float] = {}
    for j, name in enumerate(predictors):
        if p == 1:
            vifs[name] = 1.0
            continue
        others = np.delete(Xs, j, axis=1)
        Z = np.column_stack([np.ones(n), others])
        b, _ = _solve_ls(Z, Xs[:, j])
        resid = Xs[:, j] - Z @ b
        tss = float(np.sum((Xs[:, j] - np.mean(Xs[:, j])) ** 2))
        r2 = 1.0 - float(resid @ resid) / max(tss, 1e-18)
        vifs[name] = round(float(1.0 / max(1.0 - r2, 1e-6)), 3)

    return {
        "n_obs": int(n),
        "condition_number": round(cond, 3),
        "vif": vifs,
        "high_collinearity": bool(max(vifs.values(), default=1.0) >= 10.0),
    }


def build_group_leaveout_mean(
    df: pd.DataFrame,
    value_col: str,
    group_col: str,
    time_col: str,
    out_col: str | None = None,
) -> pd.Series:
    """Leave-one-observation-out peer mean within (group_col, time_col)."""
    grp_sum = df.groupby([group_col, time_col])[value_col].transform("sum")
    grp_cnt = df.groupby([group_col, time_col])[value_col].transform("count")
    val = df[value_col].fillna(0.0)
    has_val = df[value_col].notna().astype(float)
    denom = grp_cnt - has_val
    res = np.where(denom > 0, (grp_sum - val) / np.where(denom > 0, denom, 1.0), np.nan)
    return pd.Series(res, index=df.index, name=out_col or f"{value_col}_peer_mean")
