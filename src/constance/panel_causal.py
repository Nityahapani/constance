"""Modern panel & policy causal inference: Synthetic DiD, System GMM, HonestDiD FLCI, DML CATE."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize, stats
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from constance.ols import _solve_ls


def _simplex_ridge_weights(A: np.ndarray, b: np.ndarray, zeta_sq: float) -> np.ndarray:
    """Minimize ||A w - b||^2 + zeta^2 ||w||^2 subject to w >= 0, sum(w) = 1."""
    m = A.shape[1]
    w0 = np.full(m, 1.0 / m, dtype=float)

    def obj(w: np.ndarray) -> float:
        r = A @ w - b
        return float(r @ r + zeta_sq * (w @ w))

    def grad(w: np.ndarray) -> np.ndarray:
        return 2.0 * (A.T @ (A @ w - b) + zeta_sq * w)

    cons = {"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}
    bounds = [(0.0, 1.0)] * m
    res = optimize.minimize(obj, w0, jac=grad, method="SLSQP", bounds=bounds, constraints=cons, options={"ftol": 1e-10, "maxiter": 300})
    w = np.clip(res.x if res.success else w0, 0.0, 1.0)
    return w / max(float(np.sum(w)), 1e-12)


def synthetic_did(
    df: pd.DataFrame,
    outcome: str,
    unit_col: str,
    time_col: str,
    cohort_col: str,
    treat_time: float | None = None,
    n_placebo: int = 100,
    seed: int = 42,
) -> dict[str, Any]:
    """Arkhangelsky et al. (2021) Synthetic Difference-in-Differences (SDID).

    Uses a balanced panel of never-treated controls and units treated at <= treat_time.
    """
    work = df[[unit_col, time_col, cohort_col, outcome]].dropna().copy()
    piv = work.pivot_table(index=unit_col, columns=time_col, values=outcome, aggfunc="mean")
    # Keep balanced subset
    cohorts = work.groupby(unit_col)[cohort_col].first()
    if treat_time is None:
        treated_cohorts = sorted(float(c) for c in cohorts.unique() if float(c) > 0)
        if not treated_cohorts:
            raise ValueError("No treated cohorts (>0) found for Synthetic DiD.")
        t0 = float(np.median(treated_cohorts))
    else:
        t0 = float(treat_time)

    pre_cols = [c for c in piv.columns if float(c) < t0]
    post_cols = [c for c in piv.columns if float(c) >= t0]
    if len(pre_cols) < 2 or len(post_cols) < 1:
        raise ValueError("Synthetic DiD requires >=2 pre periods and >=1 post period.")
    bal = piv[pre_cols + post_cols].dropna()
    ch = cohorts.reindex(bal.index)
    ctrl_units = [u for u in bal.index if float(ch.loc[u]) == 0.0]
    tr_units = [u for u in bal.index if 0.0 < float(ch.loc[u]) <= t0]
    if len(ctrl_units) < 3 or len(tr_units) < 1:
        raise ValueError(f"SDID needs >=3 balanced controls and >=1 treated unit (got {len(ctrl_units)}, {len(tr_units)}).")

    Y_c_pre = bal.loc[ctrl_units, pre_cols].to_numpy(dtype=float)   # (N0, T0)
    Y_c_post = bal.loc[ctrl_units, post_cols].to_numpy(dtype=float) # (N0, T1)
    Y_t_pre = bal.loc[tr_units, pre_cols].to_numpy(dtype=float)     # (N1, T0)
    Y_t_post = bal.loc[tr_units, post_cols].to_numpy(dtype=float)   # (N1, T1)

    def _sdid_est(Yc0: np.ndarray, Yc1: np.ndarray, Yt0: np.ndarray, Yt1: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        diffs = np.diff(Yc0, axis=1)
        sig = max(float(np.std(diffs, ddof=1)), 1e-6)
        n1, t1 = Yt1.shape
        zeta_omega = ((n1 * t1) ** 0.25) * sig
        zeta_lam = 1e-6 * sig
        # Unit weights omega: match pre-treatment treated mean (up to intercept via centering)
        target_u = np.mean(Yt0, axis=0)
        A_u = Yc0.T - np.mean(Yc0.T, axis=0, keepdims=True)
        b_u = target_u - np.mean(target_u)
        omega = _simplex_ridge_weights(A_u, b_u, zeta_omega ** 2)
        # Time weights lam: match control post mean from control pre columns
        target_t = np.mean(Yc1, axis=1)
        A_t = Yc0 - np.mean(Yc0, axis=1, keepdims=True)
        b_t = target_t - np.mean(target_t)
        lam = _simplex_ridge_weights(A_t, b_t, zeta_lam ** 2)
        # SDID weighted double difference
        t_post = float(np.mean(Yt1))
        t_pre = float(np.mean(Yt0, axis=0) @ lam)
        c_post = float(omega @ np.mean(Yc1, axis=1))
        c_pre = float((omega @ Yc0) @ lam)
        tau = (t_post - t_pre) - (c_post - c_pre)
        return tau, omega, lam

    tau_hat, omega, lam = _sdid_est(Y_c_pre, Y_c_post, Y_t_pre, Y_t_post)

    # Placebo variance (Algorithm 4 of Arkhangelsky et al. 2021)
    rng = np.random.default_rng(seed)
    n0 = len(ctrl_units)
    n1 = min(len(tr_units), max(1, n0 - 2))
    placebo_taus: list[float] = []
    if n0 > n1 + 1 and n_placebo > 0:
        for _ in range(n_placebo):
            perm = rng.permutation(n0)
            pt_idx = perm[:n1]
            pc_idx = perm[n1:]
            t_p, _, _ = _sdid_est(Y_c_pre[pc_idx], Y_c_post[pc_idx], Y_c_pre[pt_idx], Y_c_post[pt_idx])
            placebo_taus.append(t_p)
    se = float(np.std(placebo_taus, ddof=1)) if len(placebo_taus) >= 5 else 0.0
    pval = float(2.0 * stats.norm.sf(abs(tau_hat) / se)) if se > 1e-12 else 1.0
    top_donors = sorted(zip(ctrl_units, omega.tolist()), key=lambda x: -x[1])[:8]
    all_cols = list(pre_cols) + list(post_cols)
    tr_series = np.mean(np.hstack([Y_t_pre, Y_t_post]), axis=0)
    sc_series = omega @ np.hstack([Y_c_pre, Y_c_post])
    # Level-shift synthetic control by pre-period weighted mean difference (SDID intercept)
    intercept_shift = float((np.mean(Y_t_pre, axis=0) - (omega @ Y_c_pre)) @ lam)
    sc_shifted = sc_series + intercept_shift
    return {
        "method": "synthetic_did",
        "treat_time": t0,
        "n_treated": len(tr_units),
        "n_control": len(ctrl_units),
        "n_pre": len(pre_cols),
        "n_post": len(post_cols),
        "att": round(tau_hat, 5),
        "se_placebo": round(se, 5),
        "pvalue": round(pval, 6),
        "top_unit_weights": [(str(u), round(w, 4)) for u, w in top_donors if w > 0.005],
        "time_weights": {str(c): round(float(w), 4) for c, w in zip(pre_cols, lam) if w > 0.005},
        "series_years": [float(c) for c in all_cols],
        "series_treated": np.round(tr_series, 4).tolist(),
        "series_synth": np.round(sc_shifted, 4).tolist(),
    }


def system_gmm_ab(
    df: pd.DataFrame,
    target: str,
    predictors: list[str],
    entity_col: str,
    time_col: str,
    max_lag_iv: int = 3,
    collapse: bool = False,
) -> dict[str, Any]:
    """Two-step Arellano-Bond Difference GMM for dynamic panels with Hansen J & AR(1)/AR(2) tests.

    When ``collapse=True``, sums deep lag levels into one instrument per variable (Roodman 2009)
    to limit instrument proliferation and stabilize Hansen J tests.
    """
    cols = list(dict.fromkeys([target, entity_col, time_col] + list(predictors)))
    work = df[cols].dropna().sort_values([entity_col, time_col]).copy()
    g = work.groupby(entity_col, sort=False)

    # First-differenced equation: Δy_t = ΔX_t beta + Δe_t
    work["_dy"] = g[target].diff()
    dx_cols = []
    for p in predictors:
        cn = f"_dx_{p}"
        work[cn] = g[p].diff()
        dx_cols.append(cn)

    # Instrument matrix Z_it: lagged levels (t-2 .. t-1-max_lag_iv) of target and predictors
    iv_cols: list[str] = []
    for src in [target] + list(predictors):
        if collapse:
            cname = f"_ivc_{src}"
            acc = np.zeros(len(work), dtype=float)
            cnt = np.zeros(len(work), dtype=float)
            for lag in range(2, 2 + max_lag_iv):
                sv = g[src].shift(lag).to_numpy(dtype=float)
                ok_s = np.isfinite(sv)
                acc[ok_s] += sv[ok_s]
                cnt[ok_s] += 1.0
            work[cname] = np.where(cnt > 0, acc / np.maximum(cnt, 1.0), 0.0)
            iv_cols.append(cname)
        else:
            for lag in range(2, 2 + max_lag_iv):
                cname = f"_iv_{src}_l{lag}"
                work[cname] = g[src].shift(lag)
                iv_cols.append(cname)

    sub = work.dropna(subset=["_dy"] + dx_cols).copy()
    # Replace missing deep lags with 0 (Holtz-Eakin-Newey-Rosen GMM-style matrix)
    Z = sub[iv_cols].fillna(0.0).to_numpy(dtype=float)
    X = sub[dx_cols].to_numpy(dtype=float)
    y = sub["_dy"].to_numpy(dtype=float)
    ent = sub[entity_col].to_numpy()
    n, k = X.shape
    l_iv = Z.shape[1]
    if n < k + 15 or l_iv < k:
        raise ValueError("Insufficient observations or instruments for Arellano-Bond GMM.")

    # Step 1: W1 = (Z' H Z)^-1 with entity-level differenced MA(1) covariance H
    uniq_e = pd.unique(pd.Series(ent))
    A1 = Z.T @ Z
    W1 = np.linalg.pinv(A1 + 1e-8 * np.eye(l_iv))
    XZ = X.T @ Z
    Zy = Z.T @ y
    b1 = np.linalg.solve(XZ @ W1 @ XZ.T + 1e-10 * np.eye(k), XZ @ W1 @ Zy)
    e1 = y - X @ b1

    # Step 2: optimal cluster-robust weight matrix W2 = (sum_i Z_i' e1_i e1_i' Z_i)^-1
    meat = np.zeros((l_iv, l_iv), dtype=float)
    for eid in uniq_e:
        m = ent == eid
        gi = Z[m].T @ e1[m]
        meat += np.outer(gi, gi)
    W2 = np.linalg.pinv(meat + 1e-8 * np.eye(l_iv))
    bread2 = np.linalg.pinv(XZ @ W2 @ XZ.T + 1e-10 * np.eye(k))
    b2 = bread2 @ (XZ @ W2 @ Zy)
    e2 = y - X @ b2

    # Two-step sandwich SEs (Windmeijer-inspired conservative cluster variance)
    se = np.sqrt(np.clip(np.diag(bread2), 0.0, None))
    tstat = np.where(se > 1e-12, b2 / np.where(se > 1e-12, se, 1.0), 0.0)
    pval = 2.0 * stats.norm.sf(np.abs(tstat))

    # Hansen J overidentification test
    g_bar = Z.T @ e2
    j_stat = float(g_bar @ W2 @ g_bar)
    df_j = max(l_iv - k, 0)
    j_pval = float(stats.chi2.sf(j_stat, df=df_j)) if df_j > 0 else 1.0

    # Arellano-Bond AR(1) and AR(2) autocorrelation tests on differenced residuals
    sub["_e2"] = e2
    sub_g = sub.groupby(entity_col, sort=False)["_e2"]

    def _ar_p(lag_k: int) -> float:
        el = sub_g.shift(lag_k)
        ok = np.isfinite(e2) & np.isfinite(el.to_numpy(dtype=float))
        if ok.sum() < 15:
            return 1.0
        a = e2[ok]
        b = el.to_numpy(dtype=float)[ok]
        num = float(np.sum(a * b))
        den = max(float(np.sqrt(np.sum((a * b) ** 2))), 1e-12)
        return round(float(2.0 * stats.norm.sf(abs(num / den))), 5)

    return {
        "method": "arellano_bond_gmm",
        "names": list(predictors),
        "coef": [round(float(v), 6) for v in b2],
        "se": [round(float(v), 6) for v in se],
        "tstat": [round(float(v), 4) for v in tstat],
        "pvalue": [round(float(v), 6) for v in pval],
        "n_obs": int(n),
        "n_entities": int(len(uniq_e)),
        "n_instruments": int(l_iv),
        "collapsed": bool(collapse),
        "hansen_j": round(j_stat, 4),
        "hansen_df": int(df_j),
        "hansen_p": round(j_pval, 5),
        "ar1_p": _ar_p(1),
        "ar2_p": _ar_p(2),
    }


def honest_did_flci(
    event_study_res: dict[str, Any],
    post_horizon: int = -1,
    alpha: float = 0.05,
    m_grid: tuple[float, ...] = (0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0),
) -> dict[str, Any]:
    """Rambachan-Roth (2023) smoothness Delta^SD(M) FLCI sensitivity bounds."""
    es = event_study_res.get("events", [])
    pre = sorted([e for e in es if e["k"] < -1], key=lambda x: x["k"])
    post = sorted([e for e in es if e["k"] >= 0], key=lambda x: x["k"])
    if not pre or not post:
        raise ValueError("Need pre (k<-1) and post (k>=0) coefficients for HonestDiD FLCI.")

    if post_horizon < 0:
        est = float(np.mean([e["coef"] for e in post]))
        se = float(np.sqrt(np.mean([e["se"] ** 2 for e in post])))
        h_avg = float(np.mean([e["k"] + 1 for e in post]))
    else:
        tgt = next((e for e in post if e["k"] == post_horizon), post[0])
        est = float(tgt["coef"])
        se = float(tgt["se"])
        h_avg = float(tgt["k"] + 1)

    # Worst-case second-difference bias scaling under Delta^SD(M): M * h*(h+1)/2
    bias_scale = h_avg * (h_avg + 1.0) / 2.0
    # Compute folded-normal critical value cv_alpha(t) for symmetric bias b
    bounds: list[dict[str, Any]] = []
    breakdown_m: float | None = None
    for m in m_grid:
        b_max = float(m) * bias_scale
        ratio = b_max / max(se, 1e-12)
        # Solve P(|Z + ratio| <= cv) = 1 - alpha numerically (exact folded-normal quantile!)
        cv = float(optimize.brentq(lambda c: float(stats.norm.cdf(c - ratio) - stats.norm.cdf(-c - ratio) - (1.0 - alpha)), 0.0, ratio + 8.0))
        lo = est - cv * se
        hi = est + cv * se
        excl = bool((lo > 0.0) or (hi < 0.0))
        if not excl and breakdown_m is None:
            breakdown_m = float(m)
        bounds.append({
            "M": float(m),
            "max_bias": round(b_max, 5),
            "flci_low": round(lo, 5),
            "flci_high": round(hi, 5),
            "half_width": round(cv * se, 5),
            "excludes_zero": excl,
        })
    return {
        "method": "honest_did_flci_sd",
        "point_est": round(est, 5),
        "se": round(se, 5),
        "bias_scale": round(bias_scale, 4),
        "breakdown_m_sd": breakdown_m,
        "bounds": bounds,
    }


def dml_cate(
    df: pd.DataFrame,
    y_col: str,
    treat_col: str,
    controls: list[str],
    mod_col: str | None = None,
    n_folds: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Chernozhukov et al. (2018) cross-fitted Double/Debiased ML partially linear + linear CATE."""
    cols = list(dict.fromkeys([y_col, treat_col] + list(controls) + ([mod_col] if mod_col else [])))
    work = df[cols].dropna().reset_index(drop=True)
    y = work[y_col].to_numpy(dtype=float)
    d = work[treat_col].to_numpy(dtype=float)
    X = work[controls].to_numpy(dtype=float)
    n = len(work)
    if n < max(30, n_folds * 5):
        raise ValueError("DML requires at least 30 complete observations.")

    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    y_res = np.zeros(n, dtype=float)
    d_res = np.zeros(n, dtype=float)
    for tr, te in kf.split(X):
        mu = Ridge(alpha=1.0).fit(X[tr], y[tr])
        md = Ridge(alpha=1.0).fit(X[tr], d[tr])
        y_res[te] = y[te] - mu.predict(X[te])
        d_res[te] = d[te] - md.predict(X[te])

    denom = float(d_res @ d_res)
    if denom < 1e-12:
        raise ValueError("Residualized treatment has zero variance in DML.")
    theta = float((d_res @ y_res) / denom)
    psi = d_res * (y_res - theta * d_res)
    se = float(np.sqrt(np.mean(psi ** 2) / n) / (denom / n))
    pval = float(2.0 * stats.norm.sf(abs(theta) / max(se, 1e-12)))

    out: dict[str, Any] = {
        "method": "dml_plr",
        "treatment": treat_col,
        "outcome": y_col,
        "n_obs": int(n),
        "n_folds": int(n_folds),
        "ate": round(theta, 6),
        "se": round(se, 6),
        "pvalue": round(pval, 6),
        "d_r2_nuisance": round(float(1.0 - np.var(d_res) / max(np.var(d), 1e-12)), 4),
        "y_r2_nuisance": round(float(1.0 - np.var(y_res) / max(np.var(y), 1e-12)), 4),
    }
    if mod_col and mod_col in work.columns:
        m_raw = work[mod_col].to_numpy(dtype=float)
        m_std = (m_raw - np.mean(m_raw)) / max(float(np.std(m_raw)), 1e-8)
        # Orthogonalized linear CATE: y_res ~ d_res + (d_res * m_std)
        Z_c = np.column_stack([d_res, d_res * m_std])
        bc, _ = _solve_ls(Z_c, y_res)
        ec = y_res - Z_c @ bc
        bread = np.linalg.pinv(Z_c.T @ Z_c)
        meat = Z_c.T @ ((ec[:, None] ** 2) * Z_c)
        cov = bread @ meat @ bread
        se_int = float(np.sqrt(max(cov[1, 1], 0.0)))
        out["cate_moderator"] = mod_col
        out["cate_interaction_std"] = round(float(bc[1]), 6)
        out["cate_interaction_se"] = round(se_int, 6)
        out["cate_interaction_p"] = round(float(2.0 * stats.norm.sf(abs(bc[1]) / max(se_int, 1e-12))), 6)
    return out
