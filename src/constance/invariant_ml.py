from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def fit_irm_linear(
    X: np.ndarray,
    y: np.ndarray,
    env: np.ndarray,
    penalty_weight: float = 10.0,
    l2: float = 1e-4,
) -> dict[str, Any]:
    """Linear IRMv1 (Arjovsky et al. 2019) minimizing pooled MSE + invariant gradient penalty."""
    n, p = X.shape
    mu_x = np.mean(X, axis=0)
    sd_x = np.where(np.std(X, axis=0) > 1e-9, np.std(X, axis=0), 1.0)
    Xs = (X - mu_x) / sd_x
    mu_y = float(np.mean(y))
    yc = y - mu_y

    masks = [env == lbl for lbl in pd.unique(pd.Series(env))]
    env_data = [(Xs[m], yc[m]) for m in masks if np.sum(m) >= 3]
    if len(env_data) < 2:
        env_data = [(Xs, yc)]

    def loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        err_all = Xs @ w - yc
        mse = float(np.mean(err_all ** 2)) + l2 * float(w @ w)
        grad = (2.0 / n) * (Xs.T @ err_all) + 2.0 * l2 * w

        pen = 0.0
        g_pen = np.zeros_like(w)
        for Xe, ye in env_data:
            ne = float(len(ye))
            pred = Xe @ w
            res = pred - ye
            # Scalar dummy w_d=1 gradient: d R_e(w_d * pred) / d w_d |_{w_d=1} = (2/n_e) * pred^T (pred - ye)
            g_e = (2.0 / ne) * float(pred @ res)
            pen += g_e ** 2
            dg_dw = (2.0 / ne) * (Xe.T @ (2.0 * pred - ye))
            g_pen += 2.0 * g_e * dg_dw

        pen /= len(env_data)
        g_pen /= len(env_data)
        return mse + penalty_weight * pen, grad + penalty_weight * g_pen

    w0 = np.linalg.lstsq(Xs, yc, rcond=None)[0]
    opt = minimize(loss_and_grad, w0, jac=True, method="L-BFGS-B")
    ws = opt.x
    coef = ws / sd_x
    intercept = mu_y - float(mu_x @ coef)
    return {
        "intercept": float(intercept),
        "coef": coef,
        "penalty_weight": float(penalty_weight),
        "success": bool(opt.success),
    }


def fit_group_dro_linear(
    X: np.ndarray,
    y: np.ndarray,
    env: np.ndarray,
    l2: float = 1e-2,
    n_iter: int = 80,
    eta_q: float = 0.5,
) -> dict[str, Any]:
    """Group DRO linear regression using exponentiated-gradient environment reweighting."""
    n, p = X.shape
    mu_x = np.mean(X, axis=0)
    sd_x = np.where(np.std(X, axis=0) > 1e-9, np.std(X, axis=0), 1.0)
    Xs = (X - mu_x) / sd_x
    mu_y = float(np.mean(y))
    yc = y - mu_y

    masks = [env == lbl for lbl in pd.unique(pd.Series(env))]
    env_data = [(Xs[m], yc[m]) for m in masks if np.sum(m) >= 3]
    if len(env_data) < 2:
        env_data = [(Xs, yc)]
    m_env = len(env_data)
    q = np.full(m_env, 1.0 / m_env, dtype=float)
    w = np.zeros(p, dtype=float)

    for _ in range(n_iter):
        A = l2 * np.eye(p)
        b = np.zeros(p, dtype=float)
        losses = np.empty(m_env, dtype=float)
        for i, (Xe, ye) in enumerate(env_data):
            ne = float(len(ye))
            A += (q[i] / ne) * (Xe.T @ Xe)
            b += (q[i] / ne) * (Xe.T @ ye)
        w = np.linalg.solve(A, b)
        for i, (Xe, ye) in enumerate(env_data):
            losses[i] = float(np.mean((Xe @ w - ye) ** 2))
        scale = float(np.max(losses)) if np.max(losses) > 1e-9 else 1.0
        q = q * np.exp(eta_q * (losses / scale - np.mean(losses / scale)))
        q /= np.sum(q)

    coef = w / sd_x
    intercept = mu_y - float(mu_x @ coef)
    return {
        "intercept": float(intercept),
        "coef": coef,
        "group_weights": [round(float(v), 4) for v in q],
    }
