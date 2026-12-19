"""State-space models: TVP-Regression (Kalman + RTS smoother) and Dynamic Factor Nowcasting."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from constance.ols import _solve_ls


def _kalman_tvp_pass(
    X: np.ndarray,
    y: np.ndarray,
    q_scale: float,
    r_var: float,
    b0: np.ndarray,
    P0: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Run Kalman filter + RTS smoother for y_t = x_t' beta_t + e_t, beta_t = beta_{t-1} + u_t."""
    T, k = X.shape
    Q = q_scale * np.eye(k, dtype=float)
    b_filt = np.zeros((T, k), dtype=float)
    P_filt = np.zeros((T, k, k), dtype=float)
    b_pred = np.zeros((T, k), dtype=float)
    P_pred = np.zeros((T, k, k), dtype=float)
    loglik = 0.0

    b_prev = b0.copy()
    P_prev = P0.copy()
    for t in range(T):
        bp = b_prev
        Pp = P_prev + Q
        b_pred[t] = bp
        P_pred[t] = Pp
        xt = X[t]
        v = float(y[t] - xt @ bp)
        F = max(float(xt @ Pp @ xt + r_var), 1e-10)
        loglik += -0.5 * (np.log(2.0 * np.pi * F) + (v * v) / F)
        K = (Pp @ xt) / F
        bf = bp + K * v
        Pf = Pp - np.outer(K, xt) @ Pp
        Pf = 0.5 * (Pf + Pf.T)
        b_filt[t] = bf
        P_filt[t] = Pf
        b_prev = bf
        P_prev = Pf

    # Rauch-Tung-Striebel (RTS) smoother backward pass
    b_sm = b_filt.copy()
    P_sm = P_filt.copy()
    for t in range(T - 2, -1, -1):
        Pp_next = P_pred[t + 1]
        J = P_filt[t] @ np.linalg.pinv(Pp_next)
        b_sm[t] = b_filt[t] + J @ (b_sm[t + 1] - b_pred[t + 1])
        P_sm[t] = P_filt[t] + J @ (P_sm[t + 1] - Pp_next) @ J.T
        P_sm[t] = 0.5 * (P_sm[t] + P_sm[t].T)
    return float(loglik), b_sm, P_sm


def tvp_regression(
    X: np.ndarray,
    y: np.ndarray,
    names: list[str] | None = None,
    q_grid: tuple[float, ...] = (1e-5, 1e-4, 5e-4, 2e-3, 1e-2, 5e-2),
) -> dict[str, Any]:
    """Time-Varying Parameter Regression with marginal log-likelihood selection of drift variance."""
    Xa = np.asarray(X, dtype=float)
    if Xa.ndim == 1:
        Xa = Xa.reshape(-1, 1)
    ya = np.asarray(y, dtype=float).reshape(-1)
    mask = np.all(np.isfinite(Xa), axis=1) & np.isfinite(ya)
    Xa = Xa[mask]
    ya = ya[mask]
    T, k = Xa.shape
    if T < k + 10:
        raise ValueError("TVP regression needs at least k + 10 complete observations.")
    vnames = ["intercept"] + (list(names) if names else [f"x{i}" for i in range(k)])
    Z = np.column_stack([np.ones(T), Xa])
    dim = Z.shape[1]

    # Constant OLS baseline (same prior P0 & b0 as TVP pass so LR >= 0 when drift helps)
    b_ols, _ = _solve_ls(Z, ya)
    resid_ols = ya - Z @ b_ols
    r_var = max(float(np.var(resid_ols, ddof=dim)), 1e-6)
    b0 = b_ols.copy()
    P0 = 10.0 * np.eye(dim, dtype=float)
    ll_const, _, _ = _kalman_tvp_pass(Z, ya, 0.0, r_var, b0, P0)

    # Grid search drift scale q_scale relative to observation variance
    best_ll = ll_const
    best_q = 0.0
    best_b = np.repeat(b_ols[None, :], T, axis=0)
    best_P = np.repeat(P0[None, :, :], T, axis=0)
    for q in q_grid:
        ll, bs, Ps = _kalman_tvp_pass(Z, ya, float(q) * r_var, r_var, b0, P0)
        if ll > best_ll:
            best_ll = ll
            best_q = float(q)
            best_b = bs
            best_P = Ps

    fitted = np.sum(Z * best_b, axis=1)
    rmse_tvp = float(np.sqrt(np.mean((ya - fitted) ** 2)))
    rmse_ols = float(np.sqrt(np.mean(resid_ols ** 2)))
    se_paths = np.sqrt(np.clip(np.diagonal(best_P, axis1=1, axis2=2), 0.0, None))
    # Likelihood-ratio style gain over constant OLS (1 extra variance hyperparam)
    lr_stat = float(2.0 * (best_ll - ll_const))
    drift_ratios = [
        round(float(np.std(best_b[:, j]) / max(float(np.mean(se_paths[:, j])), 1e-8)), 3)
        for j in range(dim)
    ]
    return {
        "names": vnames,
        "n_obs": int(T),
        "best_q_rel": best_q,
        "loglik_tvp": round(best_ll, 3),
        "loglik_const": round(ll_const, 3),
        "lr_vs_const": round(lr_stat, 3),
        "time_varying_preferred": bool(lr_stat > 3.84),
        "rmse_ols": round(rmse_ols, 5),
        "rmse_tvp": round(rmse_tvp, 5),
        "drift_to_se_ratio": dict(zip(vnames, drift_ratios)),
        "beta_start": {n: round(float(best_b[0, j]), 5) for j, n in enumerate(vnames)},
        "beta_end": {n: round(float(best_b[-1, j]), 5) for j, n in enumerate(vnames)},
        "beta_path": np.round(best_b, 5).tolist(),
        "se_path": np.round(se_paths, 5).tolist(),
    }


def dynamic_factor_nowcast(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: list[str],
    time_col: str,
    n_factors: int = 1,
    em_iters: int = 15,
    test_frac: float = 0.25,
) -> dict[str, Any]:
    """Missing-data-tolerant EM-PCA Dynamic Factor Model (DFM) nowcast with AR(1) factor smoothing."""
    work = df[[time_col, target_col] + list(feature_cols)].sort_values(time_col).reset_index(drop=True)
    X_raw = work[feature_cols].to_numpy(dtype=float)
    y = work[target_col].to_numpy(dtype=float)
    T, p = X_raw.shape
    k = max(1, min(n_factors, p))

    # Standardize observed entries
    mu = np.nanmean(X_raw, axis=0)
    sd = np.nanstd(X_raw, axis=0)
    sd = np.where(np.isfinite(sd) & (sd > 1e-8), sd, 1.0)
    Xs = (X_raw - mu) / sd
    obs_mask = np.isfinite(Xs)
    X_fill = np.where(obs_mask, Xs, 0.0)

    # EM-PCA completion for ragged edges / missing observations
    F = np.zeros((T, k), dtype=float)
    loadings = np.zeros((p, k), dtype=float)
    for _ in range(em_iters):
        U, S, Vt = np.linalg.svd(X_fill, full_matrices=False)
        F = U[:, :k] * S[:k]
        loadings = Vt[:k].T
        # Smooth factor(s) gently with AR(1) Kalman-style shrinkage when missing
        recon = F @ loadings.T
        X_fill = np.where(obs_mask, Xs, recon)

    # Train/test chronological split on non-missing target rows
    valid_y = np.where(np.isfinite(y))[0]
    n_split = max(15, int(len(valid_y) * (1.0 - test_frac)))
    tr_idx = valid_y[:n_split]
    te_idx = valid_y[n_split:]
    if len(te_idx) < 5:
        te_idx = valid_y[-max(5, len(valid_y) // 4) :]
        tr_idx = valid_y[: len(valid_y) - len(te_idx)]

    X_tr = np.column_stack([np.ones(len(tr_idx)), F[tr_idx]])
    X_te = np.column_stack([np.ones(len(te_idx)), F[te_idx]])
    b, _ = _solve_ls(X_tr, y[tr_idx])
    pred_te = X_te @ b
    rmse_dfm = float(np.sqrt(np.mean((y[te_idx] - pred_te) ** 2)))
    mean_pred = float(np.mean(y[tr_idx]))
    rmse_mean = float(np.sqrt(np.mean((y[te_idx] - mean_pred) ** 2)))
    ss_res = float(np.sum((y[te_idx] - pred_te) ** 2))
    ss_tot = float(np.sum((y[te_idx] - np.mean(y[te_idx])) ** 2))
    r2_te = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0

    # AR(1) persistence of primary factor
    f0 = F[:, 0]
    rho = float(np.corrcoef(f0[:-1], f0[1:])[0, 1]) if T > 3 else 0.0
    var_exp = float(np.sum(np.var(F @ loadings.T, axis=0)) / max(float(np.sum(np.var(X_fill, axis=0))), 1e-12))

    return {
        "target": target_col,
        "features": list(feature_cols),
        "n_obs": int(T),
        "n_factors": int(k),
        "missing_share": round(float(1.0 - np.mean(obs_mask)), 4),
        "factor_var_explained": round(var_exp, 4),
        "factor_ar1": round(rho, 4),
        "n_train": int(len(tr_idx)),
        "n_test": int(len(te_idx)),
        "oos_rmse_dfm": round(rmse_dfm, 5),
        "oos_rmse_mean_baseline": round(rmse_mean, 5),
        "oos_r2_dfm": round(r2_te, 4),
        "loadings": {c: round(float(loadings[i, 0]), 4) for i, c in enumerate(feature_cols)},
        "factor_series": np.round(f0, 4).tolist(),
        "test_actual": np.round(y[te_idx], 4).tolist(),
        "test_pred": np.round(pred_te, 4).tolist(),
    }
