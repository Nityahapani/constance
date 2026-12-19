from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from constance.ols import fit_ols


def revision_summary(
    first: np.ndarray,
    final: np.ndarray,
    name: str = "series",
) -> dict[str, Any]:
    """Summarize measurement revisions between first-release and final-vintage values."""
    a = np.asarray(first, dtype=float)
    b = np.asarray(final, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    n = int(len(a))
    if n < 5:
        return {"name": name, "n_obs": n, "mean_rev": 0.0, "mae_rev": 0.0, "rmse_rev": 0.0}

    rev = b - a
    bias_se = float(np.std(rev, ddof=1) / np.sqrt(n))
    bias_t = float(np.mean(rev) / bias_se) if bias_se > 1e-12 else 0.0
    bias_p = float(2.0 * stats.t.sf(abs(bias_t), df=max(n - 1, 1)))
    # Autocorrelation of revisions (lag 1): nonzero suggests forecastable/news-vs-noise violation
    if n >= 6 and np.std(rev[:-1]) > 1e-12 and np.std(rev[1:]) > 1e-12:
        ac1 = float(np.corrcoef(rev[:-1], rev[1:])[0, 1])
    else:
        ac1 = 0.0
    # Correlation of revision with initial release (zero under efficient "news", negative under "noise")
    if np.std(a) > 1e-12 and np.std(rev) > 1e-12:
        corr_init = float(np.corrcoef(a, rev)[0, 1])
        corr_final = float(np.corrcoef(b, rev)[0, 1])
    else:
        corr_init, corr_final = 0.0, 0.0

    nz = (np.abs(a) > 1e-9) & (np.abs(b) > 1e-9)
    sign_flip_rate = float(np.mean(np.sign(a[nz]) != np.sign(b[nz]))) if np.any(nz) else 0.0
    if corr_init < -0.15 and abs(corr_final) <= 0.15:
        regime = "noise"
    elif abs(corr_init) <= 0.15 and corr_final > 0.15:
        regime = "news"
    else:
        regime = "mixed"
    return {
        "name": name,
        "n_obs": n,
        "mean_rev": round(float(np.mean(rev)), 4),
        "bias_pvalue": round(bias_p, 6),
        "mae_rev": round(float(np.mean(np.abs(rev))), 4),
        "rmse_rev": round(float(np.sqrt(np.mean(rev ** 2))), 4),
        "rev_ac1": round(ac1, 4),
        "corr_with_initial": round(corr_init, 4),
        "corr_with_final": round(corr_final, 4),
        "sign_flip_rate": round(sign_flip_rate, 4),
        "mankiw_shapiro_type": regime,
    }


def revision_audit(
    df_first: pd.DataFrame,
    target_first: str,
    predictors_first: list[str],
    df_final: pd.DataFrame | None = None,
    target_final: str | None = None,
    predictors_final: list[str] | None = None,
    name: str = "revision_audit",
) -> dict[str, Any]:
    """Compare identical regression slopes on first-release/old-base vs revised/new-base data."""
    df_b = df_final if df_final is not None else df_first
    t_b = target_final or target_first
    p_b = predictors_final or list(predictors_first)
    if len(p_b) != len(predictors_first):
        raise ValueError("predictors_first and predictors_final must have the same length")

    sa = df_first[[target_first] + list(predictors_first)].dropna()
    sb = df_b[[t_b] + list(p_b)].dropna()
    if len(sa) < 10 or len(sb) < 10:
        return {"name": name, "n_first": int(len(sa)), "n_final": int(len(sb)), "sign_flip": False}

    ra = fit_ols(sa[predictors_first].to_numpy(dtype=float), sa[target_first].to_numpy(dtype=float), names=predictors_first, cov_type="hac")
    rb = fit_ols(sb[p_b].to_numpy(dtype=float), sb[t_b].to_numpy(dtype=float), names=p_b, cov_type="hac")

    coefs = []
    any_flip = False
    max_z = 0.0
    for j, (na, nb) in enumerate(zip(predictors_first, p_b)):
        ba, sea = float(ra.coef[j + 1]), float(ra.se[j + 1])
        bb, seb = float(rb.coef[j + 1]), float(rb.se[j + 1])
        diff = bb - ba
        se_diff = float(np.sqrt(max(sea ** 2 + seb ** 2, 1e-18)))
        z = diff / se_diff
        pval = float(2.0 * stats.norm.sf(abs(z)))
        flipped = bool(np.sign(ba) != np.sign(bb) and abs(ba) > 1e-6 and abs(bb) > 1e-6)
        any_flip = any_flip or flipped
        max_z = max(max_z, abs(z))
        coefs.append({
            "predictor_first": na,
            "predictor_final": nb,
            "coef_first": round(ba, 5),
            "se_first": round(sea, 5),
            "coef_final": round(bb, 5),
            "se_final": round(seb, 5),
            "delta": round(diff, 5),
            "wald_z": round(float(z), 3),
            "pvalue": round(pval, 6),
            "sign_flip": flipped,
        })

    return {
        "name": name,
        "n_first": int(len(sa)),
        "n_final": int(len(sb)),
        "r2_first": round(float(ra.r2), 4),
        "r2_final": round(float(rb.r2), 4),
        "delta_r2": round(float(rb.r2 - ra.r2), 4),
        "any_sign_flip": any_flip,
        "max_abs_wald_z": round(float(max_z), 3),
        "predictors": coefs,
    }


def compare_snapshots(
    old_df: pd.DataFrame,
    new_df: pd.DataFrame,
    numeric_cols: list[str] | None = None,
    std_threshold: float = 0.05,
) -> dict[str, Any]:
    """Detect row-count and distribution drift between two dataset snapshots."""
    cols = numeric_cols or [
        c for c in old_df.columns
        if c in new_df.columns and pd.api.types.is_numeric_dtype(old_df[c]) and pd.api.types.is_numeric_dtype(new_df[c])
    ]
    drifts: list[dict[str, Any]] = []
    for c in cols:
        o = old_df[c].dropna().to_numpy(dtype=float)
        n = new_df[c].dropna().to_numpy(dtype=float)
        if len(o) < 5 or len(n) < 5:
            continue
        sd = max(float(np.std(o)), 1e-12)
        z_shift = float((np.mean(n) - np.mean(o)) / sd)
        drifts.append({
            "column": c,
            "old_mean": round(float(np.mean(o)), 4),
            "new_mean": round(float(np.mean(n)), 4),
            "z_shift": round(z_shift, 4),
            "flagged": bool(abs(z_shift) >= std_threshold),
        })
    drifts.sort(key=lambda r: -abs(r["z_shift"]))
    return {
        "old_rows": int(len(old_df)),
        "new_rows": int(len(new_df)),
        "delta_rows": int(len(new_df) - len(old_df)),
        "n_flagged": sum(1 for d in drifts if d["flagged"]),
        "columns": drifts[:20],
    }
