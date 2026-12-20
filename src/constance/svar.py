"""Structural & Bayesian VARs: Cholesky, sign-restricted (RWZ), Proxy-SVAR, and Minnesota BVAR."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from constance.ols import _solve_ls


def _build_var_matrices(Y: np.ndarray, p: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (X, Y_dep) for VAR(p) with intercept as column 0 of X."""
    T, k = Y.shape
    if T <= p + k + 2:
        raise ValueError(f"Too few observations ({T}) for VAR({p}) with {k} variables.")
    Y_dep = Y[p:]
    parts = [np.ones((T - p, 1), dtype=float)]
    for lag in range(1, p + 1):
        parts.append(Y[p - lag : T - lag])
    X = np.hstack(parts)
    return X, Y_dep


def _companion_irfs(A_mats: list[np.ndarray], B0_inv: np.ndarray, horizon: int) -> np.ndarray:
    """Compute structural IRFs of shape (horizon+1, k_resp, k_shock)."""
    p = len(A_mats)
    k = B0_inv.shape[0]
    Psi = np.zeros((horizon + 1, k, k), dtype=float)
    Psi[0] = np.eye(k)
    for h in range(1, horizon + 1):
        acc = np.zeros((k, k), dtype=float)
        for j in range(1, min(h, p) + 1):
            acc += A_mats[j - 1] @ Psi[h - j]
        Psi[h] = acc
    return np.einsum("hij,jk->hik", Psi, B0_inv)


def _max_companion_eig(A_mats: list[np.ndarray]) -> float:
    p = len(A_mats)
    k = A_mats[0].shape[0]
    comp = np.zeros((p * k, p * k), dtype=float)
    comp[:k, :] = np.hstack(A_mats)
    if p > 1:
        comp[k:, : (p - 1) * k] = np.eye((p - 1) * k)
    eigs = np.linalg.eigvals(comp)
    return float(np.max(np.abs(eigs)))


def fit_var(
    Y: np.ndarray,
    p: int = 2,
    names: list[str] | None = None,
) -> dict[str, Any]:
    """Fit reduced-form OLS VAR(p) with stability and AIC/BIC diagnostics."""
    arr = np.asarray(Y, dtype=float)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError("VAR expects a 2D array with >= 2 variables.")
    arr = arr[np.all(np.isfinite(arr), axis=1)]
    T, k = arr.shape
    vnames = list(names) if names else [f"v{i}" for i in range(k)]
    X, Y_dep = _build_var_matrices(arr, p)
    n_eff = Y_dep.shape[0]
    B = np.empty((X.shape[1], k), dtype=float)
    for j in range(k):
        B[:, j], _ = _solve_ls(X, Y_dep[:, j])
    U = Y_dep - X @ B
    dof = max(n_eff - X.shape[1], 1)
    sigma = (U.T @ U) / dof
    sigma_mle = (U.T @ U) / n_eff
    sign, logdet = np.linalg.slogdet(sigma_mle + 1e-12 * np.eye(k))
    ld = float(logdet) if sign > 0 else float(np.log(max(float(np.linalg.det(sigma_mle + 1e-8 * np.eye(k))), 1e-18)))
    n_params = k * X.shape[1]
    aic = float(ld + 2.0 * n_params / n_eff)
    bic = float(ld + np.log(n_eff) * n_params / n_eff)
    A_mats = [B[1 + j * k : 1 + (j + 1) * k, :].T for j in range(p)]
    max_eig = _max_companion_eig(A_mats)
    return {
        "names": vnames,
        "p": int(p),
        "n_obs": int(n_eff),
        "intercept": B[0].tolist(),
        "A_mats": [a.tolist() for a in A_mats],
        "sigma": sigma.tolist(),
        "resid": U,
        "max_eig": round(max_eig, 5),
        "stable": bool(max_eig < 1.0),
        "aic": round(aic, 5),
        "bic": round(bic, 5),
    }


def svar_cholesky(
    Y: np.ndarray,
    p: int = 2,
    names: list[str] | None = None,
    horizon: int = 12,
    n_boot: int = 120,
    seed: int = 42,
) -> dict[str, Any]:
    """Recursive Cholesky SVAR with IRFs, FEVD, and residual bootstrap 16/84% bands."""
    arr = np.asarray(Y, dtype=float)
    arr = arr[np.all(np.isfinite(arr), axis=1)]
    res = fit_var(arr, p=p, names=names)
    k = len(res["names"])
    A_mats = [np.asarray(a, dtype=float) for a in res["A_mats"]]
    sigma = np.asarray(res["sigma"], dtype=float)
    P = np.linalg.cholesky(sigma + 1e-10 * np.eye(k))
    irf = _companion_irfs(A_mats, P, horizon)

    # Forecast Error Variance Decomposition (FEVD)
    fevd = np.zeros_like(irf)
    mse = np.zeros((k, k), dtype=float)
    contrib = np.zeros((k, k), dtype=float)
    for h in range(horizon + 1):
        contrib += irf[h] ** 2
        mse_diag = np.sum(contrib, axis=1, keepdims=True)
        fevd[h] = np.where(mse_diag > 1e-12, contrib / np.where(mse_diag > 1e-12, mse_diag, 1.0), 0.0)
    _ = mse

    rng = np.random.default_rng(seed)
    U = res["resid"]
    U_c = U - np.mean(U, axis=0, keepdims=True)
    intercept = np.asarray(res["intercept"], dtype=float)
    draws: list[np.ndarray] = []
    if n_boot > 0 and res["stable"]:
        T_eff = U_c.shape[0]
        for _ in range(n_boot):
            idx = rng.integers(0, T_eff, size=T_eff)
            sim = np.zeros((T_eff + p, k), dtype=float)
            sim[:p] = arr[:p]
            for t in range(T_eff):
                val = intercept + U_c[idx[t]]
                for lag in range(1, p + 1):
                    val = val + A_mats[lag - 1] @ sim[p + t - lag]
                sim[p + t] = val
            try:
                br = fit_var(sim, p=p, names=res["names"])
                bA = [np.asarray(a, dtype=float) for a in br["A_mats"]]
                bP = np.linalg.cholesky(np.asarray(br["sigma"], dtype=float) + 1e-10 * np.eye(k))
                draws.append(_companion_irfs(bA, bP, horizon))
            except np.linalg.LinAlgError:
                continue

    if draws:
        stack = np.stack(draws, axis=0)
        lo = np.percentile(stack, 16, axis=0)
        hi = np.percentile(stack, 84, axis=0)
    else:
        lo = irf
        hi = irf

    return {
        "method": "cholesky",
        "names": res["names"],
        "p": int(p),
        "n_obs": res["n_obs"],
        "horizon": int(horizon),
        "max_eig": res["max_eig"],
        "stable": res["stable"],
        "aic": res["aic"],
        "bic": res["bic"],
        "irf": irf.round(6).tolist(),
        "irf_p16": lo.round(6).tolist(),
        "irf_p84": hi.round(6).tolist(),
        "fevd": fevd.round(5).tolist(),
    }


def svar_sign_restricted(
    Y: np.ndarray,
    sign_rules: dict[tuple[int, int, int], int],
    p: int = 2,
    names: list[str] | None = None,
    horizon: int = 12,
    n_draws: int = 800,
    shock_idx: int = 0,
    seed: int = 42,
) -> dict[str, Any]:
    """Uhlig (2005) / RWZ Haar-orthogonal QR sign-restricted SVAR.

    sign_rules maps (horizon_h, response_var_idx, shock_idx) -> +1 or -1.
    """
    arr = np.asarray(Y, dtype=float)
    arr = arr[np.all(np.isfinite(arr), axis=1)]
    res = fit_var(arr, p=p, names=names)
    k = len(res["names"])
    A_mats = [np.asarray(a, dtype=float) for a in res["A_mats"]]
    sigma = np.asarray(res["sigma"], dtype=float)
    P = np.linalg.cholesky(sigma + 1e-10 * np.eye(k))

    rng = np.random.default_rng(seed)
    accepted: list[np.ndarray] = []
    for _ in range(n_draws):
        Z = rng.normal(size=(k, k))
        Q, R = np.linalg.qr(Z)
        d = np.sign(np.diag(R))
        d[d == 0] = 1.0
        Q = Q * d
        irf = _companion_irfs(A_mats, P @ Q, horizon)
        ok = True
        for (h_r, r_idx, s_idx), sgn in sign_rules.items():
            if sgn > 0 and irf[h_r, r_idx, s_idx] <= 0.0:
                ok = False
                break
            if sgn < 0 and irf[h_r, r_idx, s_idx] >= 0.0:
                ok = False
                break
        if ok:
            accepted.append(irf[:, :, shock_idx])

    acc_rate = len(accepted) / max(n_draws, 1)
    if not accepted:
        return {
            "method": "sign_restricted",
            "names": res["names"],
            "shock_idx": int(shock_idx),
            "n_draws": int(n_draws),
            "n_accepted": 0,
            "acceptance_rate": 0.0,
            "median": [],
            "p16": [],
            "p84": [],
        }
    stack = np.stack(accepted, axis=0)
    return {
        "method": "sign_restricted",
        "names": res["names"],
        "shock_idx": int(shock_idx),
        "p": int(p),
        "horizon": int(horizon),
        "n_draws": int(n_draws),
        "n_accepted": len(accepted),
        "acceptance_rate": round(acc_rate, 4),
        "median": np.median(stack, axis=0).round(6).tolist(),
        "p16": np.percentile(stack, 16, axis=0).round(6).tolist(),
        "p84": np.percentile(stack, 84, axis=0).round(6).tolist(),
    }


def svar_proxy(
    Y: np.ndarray,
    instrument: np.ndarray,
    shock_idx: int = 0,
    p: int = 2,
    names: list[str] | None = None,
    horizon: int = 12,
) -> dict[str, Any]:
    """Stock-Watson / Mertens-Ravn external-instrument Proxy-SVAR."""
    arr = np.asarray(Y, dtype=float)
    z = np.asarray(instrument, dtype=float).reshape(-1)
    if len(z) != len(arr):
        raise ValueError("Instrument length must match Y row count.")
    mask = np.all(np.isfinite(arr), axis=1) & np.isfinite(z)
    arr = arr[mask]
    z = z[mask]
    res = fit_var(arr, p=p, names=names)
    k = len(res["names"])
    U = res["resid"]
    z_eff = z[p:]
    z_c = z_eff - np.mean(z_eff)

    # First stage: u_shock ~ 1 + z
    u_s = U[:, shock_idx]
    Xz = np.column_stack([np.ones(len(z_c)), z_c])
    b1, _ = _solve_ls(Xz, u_s)
    r1 = u_s - Xz @ b1
    rss_u = float(r1 @ r1)
    rss_r = float(np.sum((u_s - np.mean(u_s)) ** 2))
    df2 = max(len(z_c) - 2, 1)
    f_stat = float(((rss_r - rss_u) / 1.0) / max(rss_u / df2, 1e-12))
    f_p = float(stats.f.sf(f_stat, 1, df2))

    # Relative impact vector s_{j} / s_{shock} = cov(u_j, z) / cov(u_shock, z)
    cov_uz = np.mean((U - np.mean(U, axis=0, keepdims=True)) * z_c[:, None], axis=0)
    denom = cov_uz[shock_idx] if abs(cov_uz[shock_idx]) > 1e-12 else 1e-12
    rel = cov_uz / denom  # normalized to unit shock on shock_idx variable

    A_mats = [np.asarray(a, dtype=float) for a in res["A_mats"]]
    B0_fake = np.zeros((k, k), dtype=float)
    B0_fake[:, 0] = rel
    irf_all = _companion_irfs(A_mats, B0_fake, horizon)[:, :, 0]
    return {
        "method": "proxy_svar",
        "names": res["names"],
        "shock_var": res["names"][shock_idx],
        "p": int(p),
        "n_obs": res["n_obs"],
        "horizon": int(horizon),
        "first_stage_f": round(f_stat, 4),
        "first_stage_p": round(f_p, 6),
        "weak_iv_warning": bool(f_stat < 10.0),
        "impact_vector": rel.round(6).tolist(),
        "irf": irf_all.round(6).tolist(),
    }


def svar_proxy_panel(
    df: pd.DataFrame,
    vars_cols: list[str],
    instrument_col: str,
    entity_col: str,
    time_col: str,
    shock_idx: int = 0,
    p: int = 2,
    horizon: int = 10,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Pooled within-entity Panel Proxy-SVAR with Anderson-Rubin weak-IV-robust CIs."""
    req = list(dict.fromkeys([entity_col, time_col, instrument_col] + list(vars_cols)))
    work = df[req].dropna().sort_values([entity_col, time_col]).copy()
    k = len(vars_cols)
    X_list, Y_list, z_list = [], [], []
    n_entities = 0
    for _, grp in work.groupby(entity_col, sort=False):
        if len(grp) <= p + 4:
            continue
        arr = grp[vars_cols].to_numpy(dtype=float)
        # Within-entity demeaning (fixed effects)
        arr_dm = arr - np.mean(arr, axis=0, keepdims=True)
        zv = grp[instrument_col].to_numpy(dtype=float)
        zv_dm = zv - np.mean(zv)
        Xg, Yg = _build_var_matrices(arr_dm, p)
        X_list.append(Xg[:, 1:])  # drop per-entity intercept (already demeaned)
        Y_list.append(Yg)
        z_list.append(zv_dm[p:])
        n_entities += 1

    if not X_list:
        raise ValueError("Insufficient panel histories for Panel Proxy-SVAR.")
    X_all = np.vstack(X_list)
    Y_all = np.vstack(Y_list)
    z_all = np.concatenate(z_list)
    n_obs = len(Y_all)

    B = np.column_stack([_solve_ls(X_all, Y_all[:, j])[0] for j in range(k)])  # (k*p, k)
    U = Y_all - X_all @ B
    A_mats = [B[lag * k : (lag + 1) * k].T for lag in range(p)]

    # First stage: u_shock ~ z
    z_c = z_all - np.mean(z_all)
    u_s = U[:, shock_idx]
    Xz = np.column_stack([np.ones(n_obs), z_c])
    b1, _ = _solve_ls(Xz, u_s)
    r1 = u_s - Xz @ b1
    rss_u = float(r1 @ r1)
    rss_r = float(np.sum((u_s - np.mean(u_s)) ** 2))
    df2 = max(n_obs - 2, 1)
    f_stat = float(((rss_r - rss_u) / 1.0) / max(rss_u / df2, 1e-12))
    f_p = float(stats.f.sf(f_stat, 1, df2))

    cov_uz = np.mean((U - np.mean(U, axis=0, keepdims=True)) * z_c[:, None], axis=0)
    denom = cov_uz[shock_idx] if abs(cov_uz[shock_idx]) > 1e-12 else 1e-12
    rel = cov_uz / denom

    # Anderson-Rubin weak-IV-robust (1-alpha) CI for each impact ratio beta_j = cov(u_j, z)/cov(u_s, z)
    c_crit = float(stats.chi2.ppf(1.0 - alpha, df=1))
    ar_cis: dict[str, list[float]] = {}
    zz = float(z_c @ z_c)
    for j, nm in enumerate(vars_cols):
        if j == shock_idx:
            ar_cis[nm] = [1.0, 1.0]
            continue
        uj = U[:, j] - np.mean(U[:, j])
        us = u_s - np.mean(u_s)
        # Quadratic AR(beta): (z'(uj - beta*us))^2 / (s_rr(beta) * zz) <= c_crit
        # Grid bracket around point estimate with wide range
        b0 = float(rel[j])
        grid = np.linspace(b0 - 8.0, b0 + 8.0, 801)
        valid = []
        for g in grid:
            rg = uj - g * us
            sig2 = float(np.sum((rg - (float(z_c @ rg) / max(zz, 1e-12)) * z_c) ** 2)) / max(n_obs - 2, 1)
            ar_stat = (float(z_c @ rg) ** 2) / max(zz * sig2, 1e-12)
            if ar_stat <= c_crit:
                valid.append(float(g))
        if valid:
            ar_cis[nm] = [round(min(valid), 4), round(max(valid), 4)]
        else:
            ar_cis[nm] = [float("-inf"), float("inf")]

    B0_fake = np.zeros((k, k), dtype=float)
    B0_fake[:, 0] = rel
    irf_all = _companion_irfs(A_mats, B0_fake, horizon)[:, :, 0]
    return {
        "method": "panel_proxy_svar",
        "names": list(vars_cols),
        "shock_var": vars_cols[shock_idx],
        "p": int(p),
        "n_entities": int(n_entities),
        "n_obs": int(n_obs),
        "horizon": int(horizon),
        "first_stage_f": round(f_stat, 4),
        "first_stage_p": round(f_p, 6),
        "weak_iv_warning": bool(f_stat < 10.0),
        "impact_vector": rel.round(6).tolist(),
        "ar_ci_95": ar_cis,
        "irf": irf_all.round(6).tolist(),
    }


def bvar_minnesota(
    Y: np.ndarray,
    p: int = 2,
    names: list[str] | None = None,
    lam1: float = 0.2,
    lam2: float = 0.5,
    prior_mean_ar1: float = 0.9,
    horizon: int = 12,
) -> dict[str, Any]:
    """Litterman (1986) Minnesota-prior Bayesian VAR (analytical posterior mean)."""
    arr = np.asarray(Y, dtype=float)
    arr = arr[np.all(np.isfinite(arr), axis=1)]
    T, k = arr.shape
    vnames = list(names) if names else [f"v{i}" for i in range(k)]
    X, Y_dep = _build_var_matrices(arr, p)
    n_x = X.shape[1]

    # Estimate own AR(1) residual scales sigma_i^2 for prior scaling
    sig = np.ones(k, dtype=float)
    for i in range(k):
        yi = arr[1:, i]
        Xi = np.column_stack([np.ones(len(yi)), arr[:-1, i]])
        bi, _ = _solve_ls(Xi, yi)
        ri = yi - Xi @ bi
        sig[i] = max(float(np.std(ri, ddof=1)), 1e-4)

    A_mats_flat = np.zeros((n_x, k), dtype=float)
    sigma_post = np.zeros((k, k), dtype=float)
    resid_post = np.zeros_like(Y_dep)
    XtX = X.T @ X
    for i in range(k):
        b0 = np.zeros(n_x, dtype=float)
        V0_diag = np.zeros(n_x, dtype=float)
        V0_diag[0] = 1e4 * (sig[i] ** 2)  # diffuse intercept
        for lag in range(1, p + 1):
            for j in range(k):
                col = 1 + (lag - 1) * k + j
                if i == j and lag == 1:
                    b0[col] = prior_mean_ar1
                scale = (lam1 ** 2) / (lag ** 2)
                if i != j:
                    scale *= (lam2 ** 2) * (sig[i] ** 2) / (sig[j] ** 2)
                V0_diag[col] = max(scale, 1e-10)
        P0 = np.diag(1.0 / V0_diag)
        # Normal-known-variance posterior precision: P0 + XtX / sig_i^2
        s2 = sig[i] ** 2
        prec = P0 + XtX / s2
        rhs = P0 @ b0 + (X.T @ Y_dep[:, i]) / s2
        bi = np.linalg.solve(prec, rhs)
        A_mats_flat[:, i] = bi
        resid_post[:, i] = Y_dep[:, i] - X @ bi

    sigma_post = (resid_post.T @ resid_post) / max(Y_dep.shape[0] - 1, 1)
    A_mats = [A_mats_flat[1 + j * k : 1 + (j + 1) * k, :].T for j in range(p)]
    P = np.linalg.cholesky(sigma_post + 1e-10 * np.eye(k))
    irf = _companion_irfs(A_mats, P, horizon)
    max_eig = _max_companion_eig(A_mats)
    return {
        "method": "bvar_minnesota",
        "names": vnames,
        "p": int(p),
        "lam1": float(lam1),
        "lam2": float(lam2),
        "n_obs": int(Y_dep.shape[0]),
        "max_eig": round(max_eig, 5),
        "stable": bool(max_eig < 1.0),
        "in_sample_rmse": [round(float(np.sqrt(np.mean(resid_post[:, i] ** 2))), 5) for i in range(k)],
        "irf": irf.round(6).tolist(),
    }
