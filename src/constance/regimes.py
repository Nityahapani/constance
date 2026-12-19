from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from constance.ols import _solve_ls, fit_ols


def _segment_ssr(X: np.ndarray, y: np.ndarray, start: int, end: int) -> float:
    Xs = X[start:end]
    ys = y[start:end]
    if Xs.shape[0] <= Xs.shape[1] + 1:
        return float("inf")
    Z = np.column_stack([np.ones(Xs.shape[0]), Xs])
    b, _ = _solve_ls(Z, ys)
    resid = ys - Z @ b
    return float(resid @ resid)


def bai_perron_breaks(
    df: pd.DataFrame,
    target: str,
    predictors: list[str],
    time_col: str,
    max_breaks: int = 3,
    trim: float = 0.15,
) -> dict[str, Any]:
    """Dynamic-programming multiple structural break detection with BIC model selection."""
    cols = list(dict.fromkeys([target, time_col] + predictors))
    work = df[cols].dropna().sort_values(time_col).reset_index(drop=True)
    n = len(work)
    k = len(predictors) + 1
    X = work[predictors].to_numpy(dtype=float)
    y = work[target].to_numpy(dtype=float)
    t_vals = work[time_col].to_numpy()
    min_seg = max(k + 3, int(np.floor(n * trim)))

    if n < 2 * min_seg:
        return {"n_obs": n, "optimal_breaks": 0, "breaks": [], "bic_by_m": {}}

    ssr_cache: dict[tuple[int, int], float] = {}

    def get_ssr(a: int, b: int) -> float:
        key = (a, b)
        if key not in ssr_cache:
            ssr_cache[key] = _segment_ssr(X, y, a, b)
        return ssr_cache[key]

    max_m = min(max_breaks, max(0, (n // min_seg) - 1))
    # Coarsen candidate cut points when series is large so DP stays sub-second on CPU.
    if n > 200:
        grid = list(np.unique(np.linspace(min_seg, n - min_seg, num=60, dtype=int)))
    else:
        grid = list(range(min_seg, n - min_seg + 1))

    dp_cost: dict[tuple[int, int], float] = {}
    dp_prev: dict[tuple[int, int], int] = {}

    ssr0 = get_ssr(0, n)
    results_m: dict[int, tuple[float, list[int]]] = {0: (ssr0, [])}

    for j in grid:
        dp_cost[(0, j)] = get_ssr(0, j)

    for m in range(1, max_m + 1):
        best_total = float("inf")
        best_cuts: list[int] = []
        if m == 1:
            for j in grid:
                if n - j < min_seg:
                    continue
                val = get_ssr(0, j) + get_ssr(j, n)
                if val < best_total:
                    best_total = val
                    best_cuts = [j]
        else:
            for j in grid:
                prev_best = float("inf")
                prev_idx = -1
                for i in grid:
                    if j - i < min_seg:
                        break
                    prev = dp_cost.get((m - 2, i), float("inf"))
                    if not np.isfinite(prev):
                        continue
                    cand = prev + get_ssr(i, j)
                    if cand < prev_best:
                        prev_best = cand
                        prev_idx = i
                dp_cost[(m - 1, j)] = prev_best
                dp_prev[(m - 1, j)] = prev_idx
                if n - j >= min_seg and np.isfinite(prev_best):
                    tot = prev_best + get_ssr(j, n)
                    if tot < best_total:
                        best_total = tot
                        cuts = [j]
                        cur = j
                        for step in range(m - 1, 0, -1):
                            cur = dp_prev[(step, cur)]
                            cuts.append(cur)
                        cuts.reverse()
                        best_cuts = cuts
        if np.isfinite(best_total):
            results_m[m] = (best_total, best_cuts)

    bic_by_m: dict[int, float] = {}
    for m, (ssr, _) in results_m.items():
        p_eff = (m + 1) * k + m
        bic_by_m[m] = round(float(n * np.log(max(ssr / n, 1e-12)) + p_eff * np.log(n)), 3)

    opt_m = min(bic_by_m, key=lambda m: bic_by_m[m])
    opt_ssr, opt_cuts = results_m[opt_m]

    seq_f: list[dict[str, Any]] = []
    for m in range(1, max_m + 1):
        if m in results_m and (m - 1) in results_m:
            ssr_prev = results_m[m - 1][0]
            ssr_curr = results_m[m][0]
            df_den = max(n - (m + 1) * k, 1)
            f_stat = ((ssr_prev - ssr_curr) / k) / max(ssr_curr / df_den, 1e-12)
            p_raw = float(stats.f.sf(f_stat, k, df_den))
            p_bonf = min(1.0, p_raw * max(len(grid), 1))
            seq_f.append({
                "m": m,
                "f_stat": round(float(f_stat), 3),
                "pvalue_bonf": round(p_bonf, 6),
                "break_values": [float(t_vals[c]) if isinstance(t_vals[c], (int, float, np.number)) else str(t_vals[c]) for c in results_m[m][1]],
            })

    opt_vals = [float(t_vals[c]) if isinstance(t_vals[c], (int, float, np.number)) else str(t_vals[c]) for c in opt_cuts]
    return {
        "n_obs": n,
        "optimal_breaks": opt_m,
        "break_indices": opt_cuts,
        "breaks": opt_vals,
        "bic_by_m": bic_by_m,
        "sequential_f": seq_f,
    }


def local_projections(
    df: pd.DataFrame,
    outcome: str,
    shock_col: str,
    time_col: str,
    controls: list[str] | None = None,
    max_horizon: int = 8,
    hac_lag: int | None = None,
    cumulative: bool = True,
    entity_col: str | None = None,
) -> list[dict[str, Any]]:
    """Jorda (2005) local projection impulse-response function with HAC SEs."""
    ctrls = list(controls or [])
    sort_cols = [entity_col, time_col] if entity_col else [time_col]
    cols = list(dict.fromkeys([outcome, shock_col, time_col] + ctrls + ([entity_col] if entity_col else [])))
    work = df[cols].dropna().sort_values(sort_cols).reset_index(drop=True)
    irf: list[dict[str, Any]] = []

    for h in range(0, max_horizon + 1):
        if entity_col:
            grp = work.groupby(entity_col)[outcome]
            y_fwd = grp.shift(-h)
            y_lag = grp.shift(1)
        else:
            y_fwd = work[outcome].shift(-h)
            y_lag = work[outcome].shift(1)
        y_h = (y_fwd - y_lag) if cumulative else y_fwd
        sub = work[[shock_col] + ctrls].copy()
        sub["_yh"] = y_h
        sub = sub.dropna()
        if len(sub) < len(ctrls) + 12:
            continue
        lag = hac_lag if hac_lag is not None else max(1, h + 1)
        X = sub[[shock_col] + ctrls].to_numpy(dtype=float)
        y = sub["_yh"].to_numpy(dtype=float)
        res = fit_ols(X, y, names=[shock_col] + ctrls, cov_type="hac", maxlags=lag)
        c = float(res.coef[1])
        se = float(res.se[1])
        irf.append({
            "h": h,
            "coef": round(c, 5),
            "se": round(se, 5),
            "ci90_low": round(c - 1.645 * se, 5),
            "ci90_high": round(c + 1.645 * se, 5),
            "ci68_low": round(c - se, 5),
            "ci68_high": round(c + se, 5),
            "pvalue": round(float(res.pvalue[1]), 6),
            "n_obs": res.n_obs,
        })
    return irf


def state_dependent_lp(
    df: pd.DataFrame,
    outcome: str,
    shock_col: str,
    state_col: str,
    time_col: str,
    controls: list[str] | None = None,
    max_horizon: int = 8,
    cumulative: bool = True,
    entity_col: str | None = None,
) -> list[dict[str, Any]]:
    """State-dependent Jorda LP comparing binary state=0 vs state=1 IRFs with Wald diff test."""
    ctrls = list(controls or [])
    sort_cols = [entity_col, time_col] if entity_col else [time_col]
    cols = list(dict.fromkeys([outcome, shock_col, state_col, time_col] + ctrls + ([entity_col] if entity_col else [])))
    work = df[cols].dropna().sort_values(sort_cols).reset_index(drop=True)
    work["_s"] = (work[state_col].astype(float) > 0.5).astype(float)
    out: list[dict[str, Any]] = []

    for h in range(0, max_horizon + 1):
        if entity_col:
            grp = work.groupby(entity_col)[outcome]
            y_h = (grp.shift(-h) - grp.shift(1)) if cumulative else grp.shift(-h)
        else:
            y_h = (work[outcome].shift(-h) - work[outcome].shift(1)) if cumulative else work[outcome].shift(-h)
        sub = work[[shock_col, "_s"] + ctrls].copy()
        sub["_yh"] = y_h
        sub["_sx"] = sub[shock_col] * sub["_s"]
        sub = sub.dropna()
        if len(sub) < len(ctrls) + 18 or sub["_s"].nunique() < 2:
            continue
        names = [shock_col, "_sx", "_s"] + ctrls
        X = sub[names].to_numpy(dtype=float)
        y = sub["_yh"].to_numpy(dtype=float)
        res = fit_ols(X, y, names=names, cov_type="hac", maxlags=max(1, h + 1))
        b0 = float(res.coef[1])
        diff = float(res.coef[2])
        b1 = b0 + diff
        se0 = float(res.se[1])
        se_diff = float(res.se[2])
        # Compute state=1 SE directly by flipping the state indicator so covariance is exact.
        names1 = [shock_col, "_s0x", "_s"] + ctrls
        sub1 = sub.copy()
        sub1["_s0"] = 1.0 - sub1["_s"]
        sub1["_s0x"] = sub1[shock_col] * sub1["_s0"]
        res1 = fit_ols(sub1[[shock_col, "_s0x", "_s"] + ctrls].to_numpy(dtype=float), y, names=names1, cov_type="hac", maxlags=max(1, h + 1))
        se1 = float(res1.se[1])
        out.append({
            "h": h,
            "state0_coef": round(b0, 5),
            "state0_se": round(se0, 5),
            "state1_coef": round(b1, 5),
            "state1_se": round(se1, 5),
            "diff_coef": round(diff, 5),
            "diff_se": round(se_diff, 5),
            "diff_pvalue": round(float(res.pvalue[2]), 6),
            "n_obs": res.n_obs,
        })
    return out
