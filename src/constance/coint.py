from __future__ import annotations

from typing import Any

import numpy as np

from constance.ols import _solve_ls

# MacKinnon (1994/2010) asymptotic critical values for ADF (constant, no trend) & Engle-Granger (2 vars).
_ADF_CRIT_C = [(0.01, -3.430), (0.05, -2.862), (0.10, -2.567)]
_EG_CRIT_2 = [(0.01, -3.900), (0.05, -3.338), (0.10, -3.046)]


def _approx_pvalue(stat: float, crit: list[tuple[float, float]]) -> float:
    p1, c1 = crit[0]
    p5, c5 = crit[1]
    p10, c10 = crit[2]
    if stat <= c1:
        return 0.005
    if stat <= c5:
        return float(p1 + (stat - c1) / (c5 - c1) * (p5 - p1))
    if stat <= c10:
        return float(p5 + (stat - c5) / (c10 - c5) * (p10 - p5))
    # Smooth tail approximation above 10% critical value.
    return float(min(0.99, p10 + 0.35 * (stat - c10) / max(abs(c10), 1.0))) if stat < 0 else 0.95


def adf_test(series: np.ndarray, max_lags: int | None = None, trend: bool = False) -> dict[str, Any]:
    """Augmented Dickey-Fuller unit-root test with BIC lag selection."""
    y = np.asarray(series, dtype=float)
    y = y[np.isfinite(y)]
    n = len(y)
    if n < 20:
        return {"n_obs": n, "lag": 0, "stat": 0.0, "pvalue_approx": 1.0, "stationary_5pct": False}

    dy = np.diff(y)
    y_lag = y[:-1]
    p_max = max_lags if max_lags is not None else max(0, min(6, int(np.floor((n - 1) ** (1.0 / 3.0)))))

    best_bic = float("inf")
    best_out: dict[str, Any] | None = None
    for p in range(0, p_max + 1):
        m = len(dy) - p
        if m <= p + 5:
            break
        yt = dy[p:]
        cols = [np.ones(m), y_lag[p:]]
        if trend:
            cols.append(np.arange(m, dtype=float))
        for j in range(1, p + 1):
            cols.append(dy[p - j : len(dy) - j])
        Z = np.column_stack(cols)
        b, _ = _solve_ls(Z, yt)
        resid = yt - Z @ b
        rss = float(resid @ resid)
        k = Z.shape[1]
        bic = m * np.log(max(rss / m, 1e-12)) + k * np.log(m)
        if bic < best_bic:
            best_bic = bic
            s2 = rss / max(m - k, 1)
            try:
                cov = s2 * np.linalg.pinv(Z.T @ Z)
                se_g = float(np.sqrt(max(cov[1, 1], 1e-18)))
            except np.linalg.LinAlgError:
                se_g = 1.0
            tstat = float(b[1] / se_g)
            crit = _ADF_CRIT_C if not trend else [(0.01, -3.96), (0.05, -3.41), (0.10, -3.13)]
            pv = _approx_pvalue(tstat, crit)
            best_out = {
                "n_obs": int(m),
                "lag": int(p),
                "stat": round(tstat, 4),
                "pvalue_approx": round(pv, 4),
                "crit_5pct": crit[1][1],
                "stationary_5pct": bool(tstat < crit[1][1]),
            }
    return best_out or {"n_obs": n, "lag": 0, "stat": 0.0, "pvalue_approx": 1.0, "stationary_5pct": False}


def engle_granger_coint(y: np.ndarray, x: np.ndarray, max_lags: int | None = None) -> dict[str, Any]:
    """Two-step Engle-Granger cointegration test between two series."""
    ya = np.asarray(y, dtype=float)
    xa = np.asarray(x, dtype=float)
    mask = np.isfinite(ya) & np.isfinite(xa)
    ya, xa = ya[mask], xa[mask]
    if len(ya) < 25:
        return {"n_obs": int(len(ya)), "stat": 0.0, "pvalue_approx": 1.0, "cointegrated_5pct": False}

    Z = np.column_stack([np.ones(len(ya)), xa])
    b, _ = _solve_ls(Z, ya)
    resid = ya - Z @ b
    adf = adf_test(resid, max_lags=max_lags, trend=False)
    pv = _approx_pvalue(adf["stat"], _EG_CRIT_2)
    return {
        "n_obs": int(len(ya)),
        "coint_slope": round(float(b[1]), 5),
        "lag": adf["lag"],
        "stat": adf["stat"],
        "crit_5pct": _EG_CRIT_2[1][1],
        "pvalue_approx": round(pv, 4),
        "cointegrated_5pct": bool(adf["stat"] < _EG_CRIT_2[1][1]),
        "y_stationary": adf_test(ya, max_lags=max_lags)["stationary_5pct"],
        "x_stationary": adf_test(xa, max_lags=max_lags)["stationary_5pct"],
    }
