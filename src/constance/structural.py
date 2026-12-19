from __future__ import annotations

from typing import Any

import numpy as np
from scipy import linalg

from constance.ols import _solve_ls


def hp_filter(y: np.ndarray, lamb: float = 100.0) -> dict[str, Any]:
    """Exact Hodrick-Prescott trend/cycle filter solving (I + lamb * D'D) * trend = y.

    Standard smoothing values: 100 (annual), 1600 (quarterly), 129600 (monthly).
    """
    arr = np.asarray(y, dtype=float).reshape(-1)
    n = len(arr)
    if n < 4:
        raise ValueError("HP filter requires at least 4 observations")
    if lamb <= 0:
        raise ValueError("lamb must be positive")

    # Second-difference matrix D of shape (n-2, n)
    eye = np.eye(n)
    d = eye[2:] - 2.0 * eye[1:-1] + eye[:-2]
    a_mat = eye + float(lamb) * (d.T @ d)
    trend = linalg.solve(a_mat, arr, assume_a="pos")
    cycle = arr - trend
    return {
        "trend": trend,
        "cycle": cycle,
        "lamb": float(lamb),
        "n_obs": int(n),
        "cycle_std": float(np.std(cycle, ddof=1)),
    }


def hamilton_filter(y: np.ndarray, h: int = 8, p: int = 4) -> dict[str, Any]:
    """Hamilton (2018) regression filter avoiding HP endpoint distortions.

    Regresses y_{t+h} on a constant and [y_t, y_{t-1}, ..., y_{t-p+1}].
    Typical defaults: (h=8, p=4) quarterly, (h=2, p=1) or (h=2, p=2) annual.
    """
    arr = np.asarray(y, dtype=float).reshape(-1)
    n = len(arr)
    if h < 1 or p < 1:
        raise ValueError("h and p must be >= 1")
    if n <= h + p + 2:
        raise ValueError(f"Series length {n} too short for h={h}, p={p}")

    # Valid t indices run from p-1 to n-h-1
    t_idx = np.arange(p - 1, n - h)
    y_dep = arr[t_idx + h]
    X = np.column_stack([np.ones(len(t_idx))] + [arr[t_idx - lag] for lag in range(p)])
    beta, _ = _solve_ls(X, y_dep)
    trend = X @ beta
    cycle = y_dep - trend
    return {
        "target_index": t_idx + h,
        "trend": trend,
        "cycle": cycle,
        "h": int(h),
        "p": int(p),
        "coef": [round(float(v), 6) for v in beta],
        "cycle_std": float(np.std(cycle, ddof=1)),
    }


def markov_regime_switch_2state(
    y: np.ndarray,
    max_iter: int = 120,
    tol: float = 1e-6,
) -> dict[str, Any]:
    """Two-state Gaussian Markov regime-switching model estimated via EM (Hamilton filter)."""
    arr = np.asarray(y, dtype=float).reshape(-1)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 12:
        raise ValueError("Need at least 12 finite observations for 2-state Markov switching")

    q25, q75 = np.percentile(arr, [25, 75])
    mu = np.array([float(q25), float(q75)], dtype=float)
    sd_all = max(float(np.std(arr)), 1e-4)
    var = np.array([0.5 * sd_all ** 2, 1.5 * sd_all ** 2], dtype=float)
    trans = np.array([[0.90, 0.10], [0.10, 0.90]], dtype=float)
    pi0 = np.array([0.5, 0.5], dtype=float)

    prev_ll = -np.inf
    gamma = np.full((n, 2), 0.5, dtype=float)
    ll = -np.inf

    for _ in range(max_iter):
        # Emission likelihoods (clipped for numerical stability)
        b_lik = np.empty((n, 2), dtype=float)
        for s in range(2):
            v = max(var[s], 1e-8)
            b_lik[:, s] = np.exp(-0.5 * ((arr - mu[s]) ** 2) / v) / np.sqrt(2.0 * np.pi * v)
        b_lik = np.clip(b_lik, 1e-300, None)

        # Scaled forward pass
        alpha = np.empty((n, 2), dtype=float)
        scale = np.empty(n, dtype=float)
        alpha[0] = pi0 * b_lik[0]
        scale[0] = max(float(np.sum(alpha[0])), 1e-300)
        alpha[0] /= scale[0]
        for t in range(1, n):
            alpha[t] = (alpha[t - 1] @ trans) * b_lik[t]
            scale[t] = max(float(np.sum(alpha[t])), 1e-300)
            alpha[t] /= scale[t]

        ll = float(np.sum(np.log(scale)))

        # Scaled backward pass
        beta = np.ones((n, 2), dtype=float)
        for t in range(n - 2, -1, -1):
            beta[t] = trans @ (b_lik[t + 1] * beta[t + 1])
            beta[t] /= scale[t + 1]

        gamma = alpha * beta
        gamma /= np.clip(np.sum(gamma, axis=1, keepdims=True), 1e-300, None)

        # Expected transitions xi_t(i, j)
        xi_sum = np.zeros((2, 2), dtype=float)
        for t in range(n - 1):
            num = (alpha[t][:, None] * trans) * (b_lik[t + 1] * beta[t + 1])[None, :]
            den = max(float(np.sum(num)), 1e-300)
            xi_sum += num / den

        # M-step
        pi0 = np.clip(gamma[0], 1e-6, None)
        pi0 /= np.sum(pi0)
        row_s = np.clip(np.sum(xi_sum, axis=1, keepdims=True), 1e-12, None)
        trans = np.clip(xi_sum / row_s, 1e-4, 1.0 - 1e-4)
        trans /= np.sum(trans, axis=1, keepdims=True)
        for s in range(2):
            w = gamma[:, s]
            ws = max(float(np.sum(w)), 1e-12)
            mu[s] = float(np.sum(w * arr) / ws)
            var[s] = max(float(np.sum(w * (arr - mu[s]) ** 2) / ws), 1e-6)

        if abs(ll - prev_ll) < tol:
            break
        prev_ll = ll

    # Label states deterministically: state 0 has lower mean
    if mu[0] > mu[1]:
        mu = mu[::-1]
        var = var[::-1]
        trans = trans[::-1, ::-1]
        gamma = gamma[:, ::-1]

    dur = [round(float(1.0 / max(1.0 - trans[s, s], 1e-6)), 3) for s in range(2)]
    k_params = 6  # 2 means, 2 vars, 2 transition probs
    bic = float(k_params * np.log(n) - 2.0 * ll)
    return {
        "n_obs": int(n),
        "means": [round(float(mu[0]), 5), round(float(mu[1]), 5)],
        "stds": [round(float(np.sqrt(var[0])), 5), round(float(np.sqrt(var[1])), 5)],
        "transition_matrix": [[round(float(v), 5) for v in row] for row in trans],
        "expected_durations": dur,
        "log_likelihood": round(ll, 4),
        "bic": round(bic, 4),
        "regime_share_high": round(float(np.mean(gamma[:, 1] >= 0.5)), 4),
        "smoothed_prob_high": gamma[:, 1],
    }
