from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from constance.ols import fit_ols


def phase_diagram(
    df: pd.DataFrame,
    target: str,
    predictor: str,
    regime_col: str,
    controls: list[str] | None = None,
    n_bins: int = 5,
    min_obs: int = 15,
    expected_sign: int | None = None,
    cov_type: str = "hc1",
) -> dict[str, Any]:
    ctrl = list(controls or [])
    cols = list(dict.fromkeys([target, predictor, regime_col] + ctrl))
    sub = df[cols].dropna().copy()
    if len(sub) < max(min_obs, 10):
        raise ValueError(f"Not enough complete observations for phase diagram: {len(sub)}")

    x_cols = [predictor] + ctrl
    pooled = fit_ols(sub[x_cols].to_numpy(dtype=float), sub[target].to_numpy(dtype=float), names=x_cols, cov_type=cov_type)
    p_idx = pooled.names.index(predictor)
    pooled_coef = float(pooled.coef[p_idx])
    ref_sign = int(np.sign(expected_sign)) if expected_sign else int(np.sign(pooled_coef))

    # Check `is_numeric_dtype` on a Series (safe when regime_col matches predictor)
    series = sub.iloc[:, sub.columns.get_loc(regime_col)]
    if pd.api.types.is_numeric_dtype(series) and series.nunique() > n_bins:
        edges = pd.qcut(series, q=n_bins, precision=2, duplicates="drop")
        sub["_bin"] = edges.astype(str)
        order = [str(cat) for cat in edges.cat.categories]
    else:
        sub["_bin"] = series.astype(str)
        order = sorted(sub["_bin"].unique().tolist())

    cells: list[dict[str, Any]] = []
    for label in order:
        part = sub[sub["_bin"] == label]
        if len(part) < max(min_obs, len(x_cols) + 3):
            continue
        fit = fit_ols(part[x_cols].to_numpy(dtype=float), part[target].to_numpy(dtype=float), names=x_cols, cov_type=cov_type)
        idx = fit.names.index(predictor)
        coef = float(fit.coef[idx])
        se = float(fit.se[idx])
        pval = float(fit.pvalue[idx])
        same_sign = bool(ref_sign == 0 or np.sign(coef) == ref_sign)
        if not same_sign:
            status = "flipped"
        elif pval < 0.05 and (abs(coef - pooled_coef) <= max(2.0 * se, 0.5 * abs(pooled_coef))):
            status = "holds"
        elif pval < 0.05:
            status = "shifted"
        else:
            status = "weak"
        cells.append({
            "bin": label,
            "n_obs": int(len(part)),
            "coef": round(coef, 5),
            "se": round(se, 5),
            "pvalue": round(pval, 6),
            "r2": round(fit.r2, 4),
            "same_sign": same_sign,
            "status": status,
        })

    return {
        "target": target,
        "predictor": predictor,
        "regime_col": regime_col,
        "controls": ctrl,
        "pooled_coef": round(pooled_coef, 5),
        "ref_sign": ref_sign,
        "cells": cells,
    }


def rolling_slope(
    df: pd.DataFrame,
    target: str,
    predictor: str,
    time_col: str,
    controls: list[str] | None = None,
    window: int = 8,
    min_obs: int = 15,
) -> list[dict[str, Any]]:
    ctrl = list(controls or [])
    cols = list(dict.fromkeys([target, predictor, time_col] + ctrl))
    sub = df[cols].dropna().sort_values(time_col).copy()
    times = sorted(sub[time_col].unique().tolist())
    if len(times) < window:
        return []

    x_cols = [predictor] + ctrl
    out: list[dict[str, Any]] = []
    for i in range(len(times) - window + 1):
        t_start, t_end = times[i], times[i + window - 1]
        part = sub[(sub[time_col] >= t_start) & (sub[time_col] <= t_end)]
        if len(part) < max(min_obs, len(x_cols) + 3):
            continue
        fit = fit_ols(part[x_cols].to_numpy(dtype=float), part[target].to_numpy(dtype=float), names=x_cols, cov_type="hc1")
        idx = fit.names.index(predictor)
        out.append({
            "start": t_start,
            "end": t_end,
            "mid": round(0.5 * (float(t_start) + float(t_end)), 2) if isinstance(t_start, (int, float)) and isinstance(t_end, (int, float)) else str(t_end),
            "n_obs": int(len(part)),
            "coef": round(float(fit.coef[idx]), 5),
            "se": round(float(fit.se[idx]), 5),
            "r2": round(fit.r2, 4),
        })
    return out
