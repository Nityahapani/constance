from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class ConformalResult:
    lower: np.ndarray
    upper: np.ndarray
    point: np.ndarray
    q_hat: np.ndarray
    coverage_target: float


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cdf = np.cumsum(w) / np.sum(w)
    idx = int(np.searchsorted(cdf, q, side="left"))
    idx = min(max(idx, 0), v.size - 1)
    return float(v[idx])


def split_conformal_interval(
    cal_resid: np.ndarray,
    pred_test: np.ndarray,
    alpha: float = 0.10,
) -> ConformalResult:
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")
    scores = np.abs(np.asarray(cal_resid, dtype=float).reshape(-1))
    point = np.asarray(pred_test, dtype=float).reshape(-1)
    n = scores.size
    if n == 0:
        raise ValueError("Calibration residuals cannot be empty")

    level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
    q = float(np.quantile(scores, level, method="higher"))
    q_arr = np.full_like(point, q, dtype=float)
    return ConformalResult(
        lower=point - q_arr,
        upper=point + q_arr,
        point=point,
        q_hat=q_arr,
        coverage_target=1.0 - alpha,
    )


def env_weighted_conformal_interval(
    X_cal: np.ndarray,
    cal_resid: np.ndarray,
    envs_cal: np.ndarray,
    X_test: np.ndarray,
    pred_test: np.ndarray,
    alpha: float = 0.10,
    bandwidth: float | None = None,
) -> ConformalResult:
    # Weights each calibration environment by RBF proximity in standardized X space,
    # adding a point mass at +inf for the finite-sample test exchangeability adjustment.
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")
    Xc = np.asarray(X_cal, dtype=float)
    Xt = np.asarray(X_test, dtype=float)
    if Xc.ndim == 1:
        Xc = Xc[:, None]
    if Xt.ndim == 1:
        Xt = Xt[:, None]
    scores = np.abs(np.asarray(cal_resid, dtype=float).reshape(-1))
    envs = np.asarray(envs_cal)
    point = np.asarray(pred_test, dtype=float).reshape(-1)

    mu = np.mean(Xc, axis=0)
    sd = np.std(Xc, axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    Xc_s = (Xc - mu) / sd
    Xt_s = (Xt - mu) / sd

    unique_envs = list(pd.unique(pd.Series(envs)))
    centroids = {}
    env_masks = {}
    for label in unique_envs:
        mask = envs == label
        env_masks[label] = mask
        centroids[label] = np.mean(Xc_s[mask], axis=0)

    if bandwidth is None:
        dists = []
        for i in range(len(unique_envs)):
            for j in range(i + 1, len(unique_envs)):
                dists.append(float(np.linalg.norm(centroids[unique_envs[i]] - centroids[unique_envs[j]])))
        bandwidth = float(np.median(dists)) if dists and np.median(dists) > 1e-6 else 1.0

    q_out = np.empty(point.size, dtype=float)
    ext_scores = np.append(scores, np.inf)
    for idx in range(Xt_s.shape[0]):
        x0 = Xt_s[idx]
        w = np.empty(scores.size, dtype=float)
        for label in unique_envs:
            d2 = float(np.sum((x0 - centroids[label]) ** 2))
            env_w = float(np.exp(-d2 / (2.0 * bandwidth ** 2)))
            mask = env_masks[label]
            # Equal total mass per environment before distance scaling
            w[mask] = env_w / max(int(np.sum(mask)), 1)
        if np.sum(w) <= 1e-15:
            w = np.ones_like(scores) / scores.size
        w_test = float(np.max(w))
        ext_w = np.append(w, w_test)
        q_out[idx] = _weighted_quantile(ext_scores, ext_w, 1.0 - alpha)

    return ConformalResult(
        lower=point - q_out,
        upper=point + q_out,
        point=point,
        q_hat=q_out,
        coverage_target=1.0 - alpha,
    )


def conformal_coverage_report(
    y_true: np.ndarray,
    interval: ConformalResult,
    envs: np.ndarray | None = None,
) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=float).reshape(-1)
    covered = (y >= interval.lower) & (y <= interval.upper)
    widths = interval.upper - interval.lower
    out: dict[str, Any] = {
        "target": interval.coverage_target,
        "empirical_coverage": float(np.mean(covered)),
        "mean_width": float(np.mean(widths)),
    }
    if envs is not None:
        env_arr = np.asarray(envs)
        by_env = {}
        for label in pd.unique(pd.Series(env_arr)):
            mask = env_arr == label
            by_env[str(label)] = {
                "n": int(np.sum(mask)),
                "coverage": float(np.mean(covered[mask])),
                "mean_width": float(np.mean(widths[mask])),
            }
        out["by_env"] = by_env
    return out


def adaptive_conformal_intervals(
    cal_residuals: np.ndarray,
    y_stream: np.ndarray,
    point_stream: np.ndarray,
    alpha: float = 0.10,
    gamma: float = 0.05,
    window: int | None = 120,
) -> dict[str, Any]:
    """Gibbs & Candes (2021) Adaptive Conformal Inference (ACI) under distribution shift.

    Updates the effective miscoverage target online:
        alpha_{t+1} = clip(alpha_t + gamma * (alpha - err_t), 0.001, 0.999)
    where err_t = 1{y_t not in [point_t - q_t, point_t + q_t]}.
    """
    scores_init = np.abs(np.asarray(cal_residuals, dtype=float).reshape(-1))
    scores_init = scores_init[np.isfinite(scores_init)]
    y_s = np.asarray(y_stream, dtype=float).reshape(-1)
    p_s = np.asarray(point_stream, dtype=float).reshape(-1)
    n = len(y_s)
    if len(scores_init) < 5 or n == 0:
        raise ValueError("ACI requires >=5 calibration residuals and a non-empty test stream.")

    buf = list(scores_init[-(window or len(scores_init)) :])
    alpha_t = float(alpha)
    lower = np.empty(n, dtype=float)
    upper = np.empty(n, dtype=float)
    alphas = np.empty(n, dtype=float)
    covered = np.empty(n, dtype=bool)
    static_q = float(np.quantile(scores_init, min(1.0, (1.0 - alpha) * (1.0 + 1.0 / len(scores_init)))))
    static_cov = np.abs(y_s - p_s) <= static_q

    for t in range(n):
        arr = np.asarray(buf, dtype=float)
        level = min(1.0, max(0.0, (1.0 - alpha_t) * (1.0 + 1.0 / max(len(arr), 1))))
        q_t = float(np.quantile(arr, level)) if level < 1.0 else float(np.max(arr) * 1.15)
        lower[t] = p_s[t] - q_t
        upper[t] = p_s[t] + q_t
        alphas[t] = alpha_t
        hit = bool(lower[t] <= y_s[t] <= upper[t])
        covered[t] = hit
        err = 0.0 if hit else 1.0
        alpha_t = float(np.clip(alpha_t + gamma * (alpha - err), 0.001, 0.999))
        buf.append(abs(float(y_s[t] - p_s[t])))
        if window and len(buf) > window:
            buf.pop(0)

    return {
        "target_coverage": round(1.0 - alpha, 4),
        "gamma": float(gamma),
        "window": window,
        "n_stream": int(n),
        "static_coverage": round(float(np.mean(static_cov)), 4),
        "aci_coverage": round(float(np.mean(covered)), 4),
        "coverage_gain_pp": round(float((np.mean(covered) - np.mean(static_cov)) * 100.0), 2),
        "static_mean_width": round(float(2.0 * static_q), 4),
        "aci_mean_width": round(float(np.mean(upper - lower)), 4),
        "alpha_final": round(float(alpha_t), 4),
    }
