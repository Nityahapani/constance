from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def _fit_simplex_weights(Y_pre_donors: np.ndarray, y_pre_treated: np.ndarray) -> np.ndarray:
    """Solve min_w ||y_pre - Y_pre @ w||^2 s.t. w >= 0, sum(w) = 1."""
    k = Y_pre_donors.shape[1]
    w0 = np.full(k, 1.0 / k, dtype=float)

    def obj(w: np.ndarray) -> float:
        r = y_pre_treated - Y_pre_donors @ w
        return float(r @ r)

    def jac(w: np.ndarray) -> np.ndarray:
        r = Y_pre_donors @ w - y_pre_treated
        return 2.0 * (Y_pre_donors.T @ r)

    cons = {"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0), "jac": lambda w: np.ones(k)}
    bounds = [(0.0, 1.0)] * k
    res = minimize(obj, w0, jac=jac, method="SLSQP", bounds=bounds, constraints=cons, options={"ftol": 1e-10, "maxiter": 400})
    w = np.clip(res.x, 0.0, 1.0)
    s = float(np.sum(w))
    return w / s if s > 0 else w0


def synthetic_control(
    df: pd.DataFrame,
    outcome: str,
    unit_col: str,
    time_col: str,
    treated_unit: str,
    treat_time: float,
    donor_units: list[str] | None = None,
    run_placebo: bool = True,
    max_placebos: int = 25,
) -> dict[str, Any]:
    """Abadie-Diamond-Hainmueller (2010) synthetic control with in-space placebo RMSPE ratio."""
    piv = df[[unit_col, time_col, outcome]].pivot_table(index=time_col, columns=unit_col, values=outcome, aggfunc="mean").sort_index()
    if treated_unit not in piv.columns:
        raise ValueError(f"treated_unit {treated_unit!r} not found in panel")
    candidates = [c for c in (donor_units if donor_units is not None else list(piv.columns)) if c != treated_unit and c in piv.columns]
    # Keep complete time rows for treated + balanced donors to avoid silent interpolation artifacts.
    y_t_all = piv[treated_unit].dropna()
    sub = piv.loc[y_t_all.index, [treated_unit] + candidates].dropna(axis=1)
    donors = [c for c in sub.columns if c != treated_unit]
    if len(donors) < 2:
        raise ValueError("Need at least 2 complete donor units for synthetic control")

    times = sub.index.to_numpy(dtype=float)
    pre_mask = times < float(treat_time)
    post_mask = ~pre_mask
    if int(np.sum(pre_mask)) < 3 or int(np.sum(post_mask)) < 1:
        raise ValueError("Need at least 3 pre-treatment periods and 1 post-treatment period")

    Y_pre = sub.loc[pre_mask, donors].to_numpy(dtype=float)
    y_pre = sub.loc[pre_mask, treated_unit].to_numpy(dtype=float)
    Y_all = sub[donors].to_numpy(dtype=float)
    y_all = sub[treated_unit].to_numpy(dtype=float)

    w = _fit_simplex_weights(Y_pre, y_pre)
    synth_all = Y_all @ w
    gap = y_all - synth_all
    pre_rmspe = float(np.sqrt(np.mean(gap[pre_mask] ** 2)))
    post_rmspe = float(np.sqrt(np.mean(gap[post_mask] ** 2)))
    ratio = post_rmspe / max(pre_rmspe, 1e-8)
    post_ate = float(np.mean(gap[post_mask]))

    weights_dict = {d: round(float(wi), 4) for d, wi in sorted(zip(donors, w), key=lambda z: -z[1]) if wi >= 0.005}
    series = [
        {
            "time": float(t),
            "treated": round(float(yt), 4),
            "synthetic": round(float(ys), 4),
            "gap": round(float(g), 4),
            "post": bool(t >= float(treat_time)),
        }
        for t, yt, ys, g in zip(times, y_all, synth_all, gap)
    ]

    placebo_ratios: list[float] = []
    if run_placebo:
        pool = donors[:max_placebos]
        for du in pool:
            other = [c for c in donors if c != du]
            if len(other) < 2:
                continue
            wp = _fit_simplex_weights(sub.loc[pre_mask, other].to_numpy(dtype=float), sub.loc[pre_mask, du].to_numpy(dtype=float))
            gp = sub[du].to_numpy(dtype=float) - sub[other].to_numpy(dtype=float) @ wp
            pr = float(np.sqrt(np.mean(gp[pre_mask] ** 2)))
            po = float(np.sqrt(np.mean(gp[post_mask] ** 2)))
            placebo_ratios.append(po / max(pr, 1e-8))

    all_ratios = [ratio] + placebo_ratios
    p_placebo = float(np.mean([r >= ratio for r in all_ratios])) if placebo_ratios else None

    return {
        "treated_unit": treated_unit,
        "treat_time": float(treat_time),
        "n_donors": len(donors),
        "n_pre": int(np.sum(pre_mask)),
        "n_post": int(np.sum(post_mask)),
        "pre_rmspe": round(pre_rmspe, 5),
        "post_rmspe": round(post_rmspe, 5),
        "rmspe_ratio": round(ratio, 4),
        "post_mean_gap": round(post_ate, 5),
        "placebo_pvalue": round(p_placebo, 4) if p_placebo is not None else None,
        "n_placebos": len(placebo_ratios),
        "weights": weights_dict,
        "series": series,
    }
