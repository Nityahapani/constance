from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
from scipy import stats

from constance.types import BreakTestResult, OLSResult


def _add_intercept(X: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones((X.shape[0], 1), dtype=float), X])


def _solve_ls(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, int]:
    u, s, vt = np.linalg.svd(X, full_matrices=False)
    tol = np.finfo(float).eps * max(X.shape) * (s[0] if s.size else 1.0)
    keep = s > tol
    rank = int(np.sum(keep))
    if rank == 0:
        return np.zeros(X.shape[1], dtype=float), 0
    s_inv = np.zeros_like(s)
    s_inv[keep] = 1.0 / s[keep]
    beta = vt.T @ (s_inv * (u.T @ y))
    return beta, rank


def _pinv_xtx(X: np.ndarray) -> np.ndarray:
    xtx = X.T @ X
    return np.linalg.pinv(xtx)


def _cov_matrix(
    X: np.ndarray,
    resid: np.ndarray,
    cov_type: str,
    df_resid: int,
    maxlags: int | None = None,
) -> np.ndarray:
    n, k = X.shape
    bread = _pinv_xtx(X)
    ct = cov_type.lower()

    if ct == "ols":
        s2 = float(resid @ resid) / max(df_resid, 1)
        return s2 * bread

    if ct == "hc1":
        scale = n / max(df_resid, 1)
        meat = (X * (resid[:, None] ** 2)).T @ X
        return scale * (bread @ meat @ bread)

    if ct == "hc3":
        h = np.einsum("ij,jk,ik->i", X, bread, X)
        denom = np.clip(1.0 - h, 1e-8, None)
        adj = resid / denom
        meat = (X * (adj[:, None] ** 2)).T @ X
        return bread @ meat @ bread

    if ct == "hac":
        lags = int(maxlags) if maxlags is not None else int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))
        lags = max(0, min(lags, n - 1))
        scores = X * resid[:, None]
        meat = scores.T @ scores
        for lag in range(1, lags + 1):
            w = 1.0 - lag / (lags + 1.0)
            gamma = scores[lag:].T @ scores[:-lag]
            meat = meat + w * (gamma + gamma.T)
        return bread @ meat @ bread

    raise ValueError(f"Unsupported cov_type: {cov_type!r}")


def fit_ols(
    X: np.ndarray,
    y: np.ndarray,
    names: list[str] | None = None,
    add_intercept: bool = True,
    cov_type: str = "hc1",
    maxlags: int | None = None,
) -> OLSResult:
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float).reshape(-1)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    n = y_arr.shape[0]
    if X_arr.shape[0] != n:
        raise ValueError("X and y must have the same number of rows")

    col_names = list(names) if names is not None else [f"x{i}" for i in range(X_arr.shape[1])]
    if add_intercept:
        design = _add_intercept(X_arr)
        full_names = ["intercept"] + col_names
    else:
        design = X_arr
        full_names = col_names

    beta, rank = _solve_ls(design, y_arr)
    resid = y_arr - design @ beta
    rss = float(resid @ resid)
    df_resid = max(n - rank, 1)
    cov = _cov_matrix(design, resid, cov_type=cov_type, df_resid=df_resid, maxlags=maxlags)
    se = np.sqrt(np.clip(np.diag(cov), 0.0, None))

    tstat = np.zeros_like(beta)
    pval = np.ones_like(beta)
    nonzero = se > 0
    tstat[nonzero] = beta[nonzero] / se[nonzero]
    pval[nonzero] = 2.0 * stats.t.sf(np.abs(tstat[nonzero]), df=df_resid)

    y_center = y_arr - (np.mean(y_arr) if add_intercept else 0.0)
    tss = float(y_center @ y_center)
    r2 = 1.0 - rss / tss if tss > 0 else 0.0
    if add_intercept and n > rank and tss > 0:
        adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / max(n - rank, 1)
    else:
        adj_r2 = r2
    rmse = float(np.sqrt(rss / max(n, 1)))

    return OLSResult(
        names=full_names,
        coef=[float(v) for v in beta],
        se=[float(v) for v in se],
        tstat=[float(v) for v in tstat],
        pvalue=[float(v) for v in pval],
        cov_type=cov_type.lower(),
        n_obs=n,
        df_resid=df_resid,
        r2=float(r2),
        adj_r2=float(adj_r2),
        rss=rss,
        rmse=rmse,
        rank=rank,
        intercept_included=add_intercept,
    )


def chow_test(
    X: np.ndarray,
    y: np.ndarray,
    break_index: int,
    break_value: Any = None,
    add_intercept: bool = True,
) -> BreakTestResult:
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float).reshape(-1)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    design = _add_intercept(X_arr) if add_intercept else X_arr
    n, k = design.shape

    if break_index <= k or (n - break_index) <= k:
        raise ValueError("break_index leaves too few observations on one side")

    b_pool, _ = _solve_ls(design, y_arr)
    rss_pool = float(np.sum((y_arr - design @ b_pool) ** 2))

    b1, _ = _solve_ls(design[:break_index], y_arr[:break_index])
    b2, _ = _solve_ls(design[break_index:], y_arr[break_index:])
    rss_split = float(
        np.sum((y_arr[:break_index] - design[:break_index] @ b1) ** 2)
        + np.sum((y_arr[break_index:] - design[break_index:] @ b2) ** 2)
    )

    df2 = n - 2 * k
    if rss_split <= 0:
        stat = float("inf") if rss_pool > 0 else 0.0
    else:
        stat = ((rss_pool - rss_split) / k) / (rss_split / df2)
    pval = float(stats.f.sf(stat, k, df2))
    crit = float(stats.f.ppf(0.95, k, df2))
    return BreakTestResult(
        test="chow",
        stat=float(stat),
        pvalue=pval,
        break_index=int(break_index),
        break_value=break_value,
        critical_5pct=crit,
        n_obs=n,
        n_params=k,
    )


@lru_cache(maxsize=64)
def _andrews_null_draws(k: int, trim_key: int, n_grid: int = 200, n_sim: int = 4000) -> np.ndarray:
    # Andrews (1993) asymptotic null: sup_t ||B_k(t)||^2 / (t (1 - t)) over [trim, 1-trim].
    trim = trim_key / 1000.0
    rng = np.random.default_rng(199305 + 31 * k + trim_key)
    dt = 1.0 / n_grid
    t = np.linspace(dt, 1.0 - dt, n_grid - 1)
    mask = (t >= trim) & (t <= 1.0 - trim)
    t_sub = t[mask]
    denom = t_sub * (1.0 - t_sub)
    max_vals = np.empty(n_sim, dtype=float)
    chunk = 500
    for start in range(0, n_sim, chunk):
        m = min(chunk, n_sim - start)
        inc = rng.normal(0.0, np.sqrt(dt), size=(m, k, n_grid))
        w = np.cumsum(inc, axis=2)
        w1 = w[:, :, -1:]
        b = w[:, :, :-1] - w1 * t[None, None, :]
        q = np.sum(b[:, :, mask] ** 2, axis=1) / denom[None, :]
        max_vals[start : start + m] = np.max(q, axis=1)
    return np.sort(max_vals)


def sup_wald_test(
    X: np.ndarray,
    y: np.ndarray,
    time_values: np.ndarray | list[Any] | None = None,
    trim: float = 0.15,
    add_intercept: bool = True,
) -> BreakTestResult:
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float).reshape(-1)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    design = _add_intercept(X_arr) if add_intercept else X_arr
    n, k = design.shape

    lo = max(k + 2, int(np.floor(trim * n)))
    hi = min(n - k - 2, int(np.ceil((1.0 - trim) * n)))
    if hi <= lo:
        raise ValueError("Sample too small for sup-Wald test with given trim")

    if time_values is not None and len(time_values) == n:
        tv = np.asarray(time_values)
        candidates = [idx for idx in range(lo, hi + 1) if tv[idx] != tv[idx - 1]]
        if not candidates:
            candidates = list(range(lo, hi + 1))
    else:
        candidates = list(range(lo, hi + 1))

    b_pool, _ = _solve_ls(design, y_arr)
    rss_pool = float(np.sum((y_arr - design @ b_pool) ** 2))

    best_stat = -1.0
    best_idx = candidates[0]
    for idx in candidates:
        b1, _ = _solve_ls(design[:idx], y_arr[:idx])
        b2, _ = _solve_ls(design[idx:], y_arr[idx:])
        rss_split = float(
            np.sum((y_arr[:idx] - design[:idx] @ b1) ** 2)
            + np.sum((y_arr[idx:] - design[idx:] @ b2) ** 2)
        )
        if rss_split <= 0:
            w_stat = float("inf") if rss_pool > 0 else 0.0
        else:
            w_stat = (n - 2 * k) * (rss_pool - rss_split) / rss_split
        if w_stat > best_stat:
            best_stat = w_stat
            best_idx = idx

    trim_key = int(round(min(max(trim, 0.05), 0.40) * 1000))
    null_draws = _andrews_null_draws(k, trim_key)
    pval = float((np.sum(null_draws >= best_stat) + 1) / (null_draws.size + 1))
    crit = float(np.quantile(null_draws, 0.95))
    bval = time_values[best_idx] if time_values is not None else best_idx
    return BreakTestResult(
        test="sup_wald",
        stat=float(best_stat),
        pvalue=pval,
        break_index=int(best_idx),
        break_value=bval,
        critical_5pct=crit,
        n_obs=n,
        n_params=k,
    )
