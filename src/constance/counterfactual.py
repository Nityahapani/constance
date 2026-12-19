from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from constance.conformal import env_weighted_conformal_interval
from constance.invariance import anchor_regression, icp
from constance.ols import fit_ols


def simulate_shift(
    df: pd.DataFrame,
    target: str,
    predictors: list[str],
    env_col: str,
    shocks: dict[str, float],
    gamma: float = 5.0,
    alpha: float = 0.10,
    target_env: Any | None = None,
    use_icp: bool = False,
    icp_alpha: float = 0.05,
) -> dict[str, Any]:
    cols = [target, env_col] + list(predictors)
    sub = df[cols].dropna().copy()
    if len(sub) < max(20, len(predictors) + 6):
        raise ValueError(f"Not enough complete observations for shift simulation: {len(sub)}")

    X = sub[predictors].to_numpy(dtype=float)
    y = sub[target].to_numpy(dtype=float)
    envs = sub[env_col].to_numpy()

    if target_env is not None:
        base_mask = sub[env_col].astype(str) == str(target_env)
        if not np.any(base_mask):
            raise ValueError(f"target_env {target_env!r} not found in column {env_col!r}")
        base_row = np.mean(X[base_mask], axis=0)
        base_label = str(target_env)
    else:
        base_row = np.mean(X, axis=0)
        base_label = "sample_mean"

    shocked_row = base_row.copy()
    applied: dict[str, float] = {}
    for k, delta in shocks.items():
        if k not in predictors:
            raise ValueError(f"Shock variable {k!r} not in predictors {predictors}")
        shocked_row[predictors.index(k)] += float(delta)
        applied[k] = float(delta)

    pair = np.vstack([base_row, shocked_row])

    ols_fit = fit_ols(X, y, names=predictors, add_intercept=True, cov_type="hc1")
    ols_b = np.array(ols_fit.coef[1:], dtype=float)
    ols_i = float(ols_fit.coef[0])
    ols_pred = ols_i + pair @ ols_b
    ols_delta = float(ols_pred[1] - ols_pred[0])

    ar_fit = anchor_regression(X, y, envs, gamma=gamma, names=predictors)
    ar_b = np.array(ar_fit.coef, dtype=float)
    ar_pred = ar_fit.intercept + pair @ ar_b
    ar_delta = float(ar_pred[1] - ar_pred[0])

    # Calibrate environment-weighted conformal bands on Anchor residuals
    ar_resid = y - (ar_fit.intercept + X @ ar_b)
    ar_iv = env_weighted_conformal_interval(X, ar_resid, envs, pair, ar_pred, alpha=alpha)

    ols_resid = y - (ols_i + X @ ols_b)
    ols_iv = env_weighted_conformal_interval(X, ols_resid, envs, pair, ols_pred, alpha=alpha)

    icp_info = None
    if use_icp:
        icp_res = icp(X, y, envs, names=predictors, alpha=icp_alpha)
        sel = icp_res.estimate if icp_res.estimate else []
        if sel:
            idx = [predictors.index(p) for p in sel]
            fit_i = fit_ols(X[:, idx], y, names=sel, add_intercept=True, cov_type="hc1")
            pi_pred = fit_i.coef[0] + pair[:, idx] @ np.array(fit_i.coef[1:], dtype=float)
            icp_info = {
                "status": icp_res.status,
                "selected": sel,
                "baseline_pred": round(float(pi_pred[0]), 5),
                "shocked_pred": round(float(pi_pred[1]), 5),
                "delta": round(float(pi_pred[1] - pi_pred[0]), 5),
            }
        else:
            icp_info = {
                "status": icp_res.status,
                "selected": sel,
                "baseline_pred": None,
                "shocked_pred": None,
                "delta": None,
            }

    sign_disagree = bool(
        abs(ols_delta) > 1e-9
        and abs(ar_delta) > 1e-9
        and np.sign(ols_delta) != np.sign(ar_delta)
    )
    rel_gap = float(abs(ar_delta - ols_delta) / max(abs(ols_delta), 1e-9))

    return {
        "target": target,
        "predictors": list(predictors),
        "env_col": env_col,
        "baseline_env": base_label,
        "shocks": applied,
        "gamma": float(gamma),
        "coverage_target": round(1.0 - alpha, 4),
        "pooled_ols": {
            "coef": {p: round(float(ols_b[i]), 5) for i, p in enumerate(predictors)},
            "baseline_pred": round(float(ols_pred[0]), 5),
            "shocked_pred": round(float(ols_pred[1]), 5),
            "delta": round(ols_delta, 5),
            "shocked_interval": [round(float(ols_iv.lower[1]), 5), round(float(ols_iv.upper[1]), 5)],
        },
        "anchor": {
            "coef": {p: round(float(ar_b[i]), 5) for i, p in enumerate(predictors)},
            "baseline_pred": round(float(ar_pred[0]), 5),
            "shocked_pred": round(float(ar_pred[1]), 5),
            "delta": round(ar_delta, 5),
            "shocked_interval": [round(float(ar_iv.lower[1]), 5), round(float(ar_iv.upper[1]), 5)],
        },
        "icp": icp_info,
        "sign_disagreement": sign_disagree,
        "relative_delta_gap": round(rel_gap, 4),
    }
