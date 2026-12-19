from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats

from constance.conformal import split_conformal_interval


def diebold_mariano_test(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    h: int = 1,
    loss: str = "mse",
) -> dict[str, Any]:
    """Harvey-Leybourne-Newbold (1997) finite-sample Diebold-Mariano forecast test."""
    yt = np.asarray(y_true, dtype=float)
    ea = yt - np.asarray(pred_a, dtype=float)
    eb = yt - np.asarray(pred_b, dtype=float)
    if loss == "mse":
        d = ea ** 2 - eb ** 2
    elif loss == "mae":
        d = np.abs(ea) - np.abs(eb)
    else:
        raise ValueError("loss must be 'mse' or 'mae'")

    n = len(d)
    if n < 10:
        return {"dm_stat": 0.0, "pvalue": 1.0, "mean_diff": 0.0, "better": "tie", "n_obs": n}

    d_bar = float(np.mean(d))
    dc = d - d_bar
    gamma0 = float(np.sum(dc ** 2) / n)
    var = gamma0
    for k in range(1, min(h, n - 1)):
        gk = float(np.sum(dc[k:] * dc[:-k]) / n)
        var += 2.0 * gk
    var_bar = max(var / n, 1e-18)
    dm = d_bar / np.sqrt(var_bar)
    # Harvey-Leybourne-Newbold small-sample adjustment
    adj = np.sqrt(max((n + 1 - 2 * h + h * (h - 1) / n) / n, 1e-6))
    hln = float(dm * adj)
    pval = float(2.0 * stats.t.sf(abs(hln), df=max(n - 1, 1)))
    better = "a" if d_bar < 0 else ("b" if d_bar > 0 else "tie")
    return {
        "dm_stat": round(hln, 4),
        "pvalue": round(pval, 6),
        "mean_diff": round(d_bar, 5),
        "better": better,
        "loss": loss,
        "n_obs": int(n),
    }


def conformal_calibration_curve(
    train_resid: np.ndarray,
    y_test: np.ndarray,
    pred_test: np.ndarray,
    alphas: tuple[float, ...] = (0.05, 0.10, 0.20, 0.30, 0.50),
) -> list[dict[str, Any]]:
    """Empirical coverage, mean width, and Winkler score across nominal levels."""
    yt = np.asarray(y_test, dtype=float)
    pt = np.asarray(pred_test, dtype=float)
    rows = []
    for a in alphas:
        iv = split_conformal_interval(train_resid, pt, alpha=a)
        below = np.maximum(0.0, iv.lower - yt)
        above = np.maximum(0.0, yt - iv.upper)
        width = iv.upper - iv.lower
        winkler = width + (2.0 / a) * (below + above)
        cov = float(np.mean((yt >= iv.lower) & (yt <= iv.upper)))
        rows.append({
            "alpha": float(a),
            "nominal": round(1.0 - a, 3),
            "empirical": round(cov, 4),
            "gap": round(cov - (1.0 - a), 4),
            "mean_width": round(float(np.mean(width)), 4),
            "winkler": round(float(np.mean(winkler)), 4),
        })
    return rows
