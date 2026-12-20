from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from constance.ols import _solve_ls, fit_ols, sup_wald_test
from constance.types import AnchorResult, ICPResult, LawAudit


def _env_groups(envs: np.ndarray, min_size: int = 3) -> list[tuple[Any, np.ndarray]]:
    groups: list[tuple[Any, np.ndarray]] = []
    for label in pd.unique(pd.Series(envs)):
        mask = envs == label
        if int(np.sum(mask)) >= min_size:
            groups.append((label, mask))
    return groups


def icp(
    X: np.ndarray,
    y: np.ndarray,
    envs: np.ndarray,
    names: list[str] | None = None,
    alpha: float = 0.05,
    max_subset_size: int | None = None,
    min_env_size: int = 3,
    demean_env: bool = False,
) -> ICPResult:
    # Peters, Buhlmann & Meinshausen (2016), Method II (mean t-test + variance F-test).
    # When demean_env=True, env means are removed first to test slope invariance up to additive level shifts.
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float).reshape(-1)
    env_arr = np.asarray(envs)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    n, p = X_arr.shape
    col_names = list(names) if names is not None else [f"x{i}" for i in range(p)]

    groups = _env_groups(env_arr, min_size=min_env_size)
    if len(groups) < 2:
        return ICPResult(
            predictors=col_names,
            estimate=None,
            accepted_sets=[],
            predictor_pvalues={c: 1.0 for c in col_names},
            set_pvalues={},
            n_environments=len(groups),
            alpha=alpha,
            status="rejected",
        )

    keep_mask = np.zeros(n, dtype=bool)
    for _, m in groups:
        keep_mask |= m
    X_use = X_arr[keep_mask]
    y_use = y_arr[keep_mask]
    env_use = env_arr[keep_mask]
    if demean_env:
        X_use = _demean_by_group(X_use, env_use)
        y_use = _demean_by_group(y_use, env_use)
    groups = _env_groups(env_use, min_size=min_env_size)
    m_envs = len(groups)

    limit = p if max_subset_size is None else min(p, max_subset_size)
    set_pvalues: dict[str, float] = {}
    accepted_idx: list[tuple[int, ...]] = []
    subset_scores: list[tuple[tuple[int, ...], float]] = []

    for r in range(0, limit + 1):
        for comb in combinations(range(p), r):
            if comb:
                design = np.column_stack([np.ones(X_use.shape[0]), X_use[:, comb]])
            else:
                design = np.ones((X_use.shape[0], 1))
            beta, _ = _solve_ls(design, y_use)
            resid = y_use - design @ beta

            min_p = 1.0
            for _, mask in groups:
                re = resid[mask]
                rc = resid[~mask]
                if re.size < 2 or rc.size < 2:
                    continue
                ve = float(np.var(re, ddof=1))
                vc = float(np.var(rc, ddof=1))
                if ve <= 1e-18 and vc <= 1e-18:
                    p_var = 1.0
                    p_mean = 1.0 if np.allclose(np.mean(re), np.mean(rc), atol=1e-9) else 0.0
                else:
                    # Direct Welch t-test avoids scipy catastrophic-cancellation RuntimeWarning on near-constant slices
                    se_m = float(np.sqrt(ve / re.size + vc / rc.size))
                    if se_m <= 1e-15:
                        p_mean = 1.0 if np.allclose(np.mean(re), np.mean(rc), atol=1e-9) else 0.0
                    else:
                        t_val = abs(float(np.mean(re) - np.mean(rc))) / se_m
                        num_df = (ve / re.size + vc / rc.size) ** 2
                        den_df = ((ve / re.size) ** 2 / (re.size - 1)) + ((vc / rc.size) ** 2 / (rc.size - 1))
                        df_w = max(num_df / max(den_df, 1e-30), 1.0)
                        p_mean = float(2.0 * stats.t.sf(t_val, df=df_w))
                    if vc <= 1e-18 or ve <= 1e-18:
                        p_var = 0.0 if abs(ve - vc) > 1e-12 else 1.0
                    else:
                        f_stat = ve / vc
                        df1 = re.size - 1
                        df2 = rc.size - 1
                        cdf = stats.f.cdf(f_stat, df1, df2)
                        sf = stats.f.sf(f_stat, df1, df2)
                        p_var = float(min(1.0, 2.0 * min(cdf, sf)))
                min_p = min(min_p, float(p_mean), p_var)

            p_adj = float(min(1.0, 2.0 * m_envs * min_p))
            key = ",".join(col_names[i] for i in comb) if comb else "<empty>"
            set_pvalues[key] = p_adj
            subset_scores.append((comb, p_adj))
            if p_adj > alpha:
                accepted_idx.append(comb)

    pred_pvals: dict[str, float] = {}
    for j, col in enumerate(col_names):
        omitting = [pv for comb, pv in subset_scores if j not in comb]
        pred_pvals[col] = float(max(omitting)) if omitting else 1.0

    if not accepted_idx:
        return ICPResult(
            predictors=col_names,
            estimate=None,
            accepted_sets=[],
            predictor_pvalues=pred_pvals,
            set_pvalues=set_pvalues,
            n_environments=m_envs,
            alpha=alpha,
            status="rejected",
        )

    inter = set(accepted_idx[0])
    for comb in accepted_idx[1:]:
        inter &= set(comb)
    estimate = [col_names[i] for i in sorted(inter)]
    accepted_names = [[col_names[i] for i in c] for c in accepted_idx]
    status = "identified" if estimate else "ambiguous"

    return ICPResult(
        predictors=col_names,
        estimate=estimate,
        accepted_sets=accepted_names,
        predictor_pvalues=pred_pvals,
        set_pvalues=set_pvalues,
        n_environments=m_envs,
        alpha=alpha,
        status=status,
    )


def _anchor_design(envs: np.ndarray, anchor_matrix: np.ndarray | None = None) -> np.ndarray:
    if anchor_matrix is not None:
        A = np.asarray(anchor_matrix, dtype=float)
        if A.ndim == 1:
            A = A[:, None]
    else:
        dummies = pd.get_dummies(pd.Series(envs), dtype=float)
        A = dummies.to_numpy()
    return A - np.mean(A, axis=0, keepdims=True)


def anchor_regression(
    X: np.ndarray,
    y: np.ndarray,
    envs: np.ndarray,
    gamma: float = 1.0,
    names: list[str] | None = None,
    anchor_matrix: np.ndarray | None = None,
) -> AnchorResult:
    # Rothenhausler, Meinshausen, Buhlmann & Peters (2021):
    # gamma=0 is partialling out A, gamma=1 is OLS, gamma->inf approaches 2SLS.
    if gamma < 0:
        raise ValueError("gamma must be >= 0")
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float).reshape(-1)
    env_arr = np.asarray(envs)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    col_names = list(names) if names is not None else [f"x{i}" for i in range(X_arr.shape[1])]

    x_mean = np.mean(X_arr, axis=0)
    y_mean = float(np.mean(y_arr))
    Xc = X_arr - x_mean
    yc = y_arr - y_mean

    A = _anchor_design(env_arr, anchor_matrix)
    u, s, _ = np.linalg.svd(A, full_matrices=False)
    tol = np.finfo(float).eps * max(A.shape) * (s[0] if s.size else 1.0)
    u_pos = u[:, s > tol]

    w = np.sqrt(gamma) - 1.0
    if u_pos.shape[1] > 0:
        Xt = Xc + w * (u_pos @ (u_pos.T @ Xc))
        yt = yc + w * (u_pos @ (u_pos.T @ yc))
    else:
        Xt, yt = Xc, yc

    beta, _ = _solve_ls(Xt, yt)
    intercept = float(y_mean - x_mean @ beta)
    resid = y_arr - (intercept + X_arr @ beta)
    rmse_in = float(np.sqrt(np.mean(resid ** 2)))

    env_rmses: dict[str, float] = {}
    for label in pd.unique(pd.Series(env_arr)):
        mask = env_arr == label
        env_rmses[str(label)] = float(np.sqrt(np.mean(resid[mask] ** 2)))
    worst = max(env_rmses.values()) if env_rmses else rmse_in

    return AnchorResult(
        names=col_names,
        gamma=float(gamma),
        intercept=intercept,
        coef=[float(v) for v in beta],
        rmse_in=rmse_in,
        worst_env_rmse=float(worst),
        env_rmses=env_rmses,
    )


def select_anchor_gamma(
    X: np.ndarray,
    y: np.ndarray,
    envs: np.ndarray,
    gammas: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 100.0),
    names: list[str] | None = None,
    anchor_matrix: np.ndarray | None = None,
) -> dict[str, Any]:
    # Leave-one-environment-out CV over gamma
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float).reshape(-1)
    env_arr = np.asarray(envs)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    A_arr = np.asarray(anchor_matrix, dtype=float) if anchor_matrix is not None else None
    groups = _env_groups(env_arr, min_size=3)
    if len(groups) < 2:
        fit = anchor_regression(X_arr, y_arr, env_arr, gamma=1.0, names=names, anchor_matrix=A_arr)
        return {"best_gamma": 1.0, "cv_curve": [], "fit": fit}

    cv_curve = []
    best_g = 1.0
    best_score = float("inf")
    for g in gammas:
        env_mses = []
        for _, mask in groups:
            tr = ~mask
            A_tr = A_arr[tr] if A_arr is not None else None
            fit_tr = anchor_regression(X_arr[tr], y_arr[tr], env_arr[tr], gamma=g, names=names, anchor_matrix=A_tr)
            pred = fit_tr.intercept + X_arr[mask] @ np.array(fit_tr.coef, dtype=float)
            env_mses.append(float(np.mean((y_arr[mask] - pred) ** 2)))
        mean_rmse = float(np.sqrt(np.mean(env_mses)))
        worst_rmse = float(np.sqrt(np.max(env_mses)))
        cv_curve.append({"gamma": float(g), "mean_loeo_rmse": round(mean_rmse, 5), "worst_loeo_rmse": round(worst_rmse, 5)})
        if mean_rmse < best_score:
            best_score = mean_rmse
            best_g = float(g)

    best_fit = anchor_regression(X_arr, y_arr, env_arr, gamma=best_g, names=names, anchor_matrix=A_arr)
    return {"best_gamma": best_g, "cv_curve": cv_curve, "fit": best_fit}


def nonlinear_icp(
    X: np.ndarray,
    y: np.ndarray,
    envs: np.ndarray,
    names: list[str] | None = None,
    alpha: float = 0.05,
    degree: int = 2,
    max_subset_size: int | None = None,
    min_env_size: int = 8,
) -> ICPResult:
    # Polynomial conditional mean + KS two-sample residual distribution invariance test.
    from sklearn.preprocessing import PolynomialFeatures

    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float).reshape(-1)
    env_arr = np.asarray(envs)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    n, p = X_arr.shape
    col_names = list(names) if names is not None else [f"x{i}" for i in range(p)]

    groups = _env_groups(env_arr, min_size=min_env_size)
    if len(groups) < 2:
        return ICPResult(col_names, None, [], {c: 1.0 for c in col_names}, {}, len(groups), alpha, "rejected")

    keep_mask = np.zeros(n, dtype=bool)
    for _, m in groups:
        keep_mask |= m
    X_use = X_arr[keep_mask]
    y_use = y_arr[keep_mask]
    env_use = env_arr[keep_mask]
    groups = _env_groups(env_use, min_size=min_env_size)
    m_envs = len(groups)

    limit = p if max_subset_size is None else min(p, max_subset_size)
    set_pvalues: dict[str, float] = {}
    accepted_idx: list[tuple[int, ...]] = []
    subset_scores: list[tuple[tuple[int, ...], float]] = []

    for r in range(0, limit + 1):
        for comb in combinations(range(p), r):
            if comb:
                xs = X_use[:, comb]
                mu = np.mean(xs, axis=0)
                sd = np.where(np.std(xs, axis=0) > 1e-12, np.std(xs, axis=0), 1.0)
                poly = PolynomialFeatures(degree=degree, include_bias=True)
                design = poly.fit_transform((xs - mu) / sd)
            else:
                design = np.ones((X_use.shape[0], 1))
            beta, _ = _solve_ls(design, y_use)
            resid = y_use - design @ beta

            min_p = 1.0
            for _, mask in groups:
                re = resid[mask]
                rc = resid[~mask]
                if re.size < 4 or rc.size < 4:
                    continue
                ks_p = float(stats.ks_2samp(re, rc).pvalue)
                min_p = min(min_p, ks_p)

            p_adj = float(min(1.0, m_envs * min_p))
            key = ",".join(col_names[i] for i in comb) if comb else "<empty>"
            set_pvalues[key] = p_adj
            subset_scores.append((comb, p_adj))
            if p_adj > alpha:
                accepted_idx.append(comb)

    pred_pvals = {
        col: float(max([pv for comb, pv in subset_scores if j not in comb], default=1.0))
        for j, col in enumerate(col_names)
    }
    if not accepted_idx:
        return ICPResult(col_names, None, [], pred_pvals, set_pvalues, m_envs, alpha, "rejected")

    inter = set(accepted_idx[0])
    for comb in accepted_idx[1:]:
        inter &= set(comb)
    estimate = [col_names[i] for i in sorted(inter)]
    accepted_names = [[col_names[i] for i in c] for c in accepted_idx]
    return ICPResult(
        predictors=col_names,
        estimate=estimate,
        accepted_sets=accepted_names,
        predictor_pvalues=pred_pvals,
        set_pvalues=set_pvalues,
        n_environments=m_envs,
        alpha=alpha,
        status="identified" if estimate else "ambiguous",
    )


def _demean_by_group(arr: np.ndarray, groups: np.ndarray) -> np.ndarray:
    out = np.asarray(arr, dtype=float).copy()
    for label in pd.unique(pd.Series(groups)):
        mask = groups == label
        out[mask] -= np.mean(out[mask], axis=0)
    return out


def _slope_heterogeneity(env_fits: list[tuple[np.ndarray, np.ndarray]], k_slope: int) -> tuple[float, float]:
    # Random-effects-style multivariate Wald test comparing per-env slope vectors.
    if len(env_fits) < 2:
        return 0.0, 1.0
    inv_vars = []
    sum_w = np.zeros((k_slope, k_slope))
    sum_wb = np.zeros(k_slope)
    for b, cov in env_fits:
        w = np.linalg.pinv(cov)
        inv_vars.append((b, w))
        sum_w += w
        sum_wb += w @ b
    b_bar = np.linalg.pinv(sum_w) @ sum_wb
    q = 0.0
    for b, w in inv_vars:
        diff = b - b_bar
        q += float(diff @ w @ diff)
    df = k_slope * (len(env_fits) - 1)
    pval = float(stats.chi2.sf(max(q, 0.0), df=df))
    return float(max(q, 0.0)), pval


def audit_law(
    df: pd.DataFrame,
    target: str,
    predictors: list[str],
    env_col: str,
    name: str | None = None,
    time_col: str | None = None,
    expected_signs: dict[str, int] | None = None,
    alpha: float = 0.05,
    gammas: tuple[float, ...] = (0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 100.0),
    min_env_obs: int = 5,
    run_icp: bool = True,
    max_icp_predictors: int = 8,
    icp_demean: bool = False,
) -> LawAudit:
    cols = [target] + list(predictors) + [env_col]
    if time_col and time_col not in cols:
        cols.append(time_col)
    sub = df[cols].dropna().copy()
    if len(sub) < max(10, len(predictors) + 4):
        raise ValueError(f"Not enough complete observations for law audit: {len(sub)}")

    X = sub[predictors].to_numpy(dtype=float)
    y = sub[target].to_numpy(dtype=float)
    envs = sub[env_col].to_numpy()

    pooled = fit_ols(X, y, names=predictors, add_intercept=True, cov_type="hc1")
    pooled_slopes = np.array(pooled.coef[1:], dtype=float)
    pooled_ts = np.array(pooled.tstat[1:], dtype=float)
    if expected_signs:
        sign_cols = [i for i, p in enumerate(predictors) if p in expected_signs and expected_signs[p] != 0]
    else:
        sig_cols = [i for i in range(len(predictors)) if abs(pooled_ts[i]) >= 2.0]
        sign_cols = sig_cols if sig_cols else list(range(len(predictors)))
    ref_signs = {
        p: (int(np.sign(expected_signs[p])) if expected_signs and p in expected_signs else int(np.sign(pooled_slopes[i])))
        for i, p in enumerate(predictors)
    }

    groups = _env_groups(envs, min_size=min_env_obs)
    if len(groups) < 2:
        groups = _env_groups(envs, min_size=3)
    fe_res = None
    if len(groups) >= 2:
        X_dm = _demean_by_group(X, envs)
        y_dm = _demean_by_group(y, envs)
        fe_res = fit_ols(X_dm, y_dm, names=predictors, add_intercept=False, cov_type="hc1")

    env_table: list[dict[str, Any]] = []
    env_fits_for_q: list[tuple[np.ndarray, np.ndarray]] = []
    sign_matches: list[float] = []
    loeo_r2s: list[float] = []

    for label, mask in groups:
        Xe, ye = X[mask], y[mask]
        if Xe.shape[0] <= len(predictors) + 2:
            continue
        fit_e = fit_ols(Xe, ye, names=predictors, add_intercept=True, cov_type="hc1")
        slopes_e = np.array(fit_e.coef[1:], dtype=float)
        ses_e = np.array(fit_e.se[1:], dtype=float)
        active = [i for i in sign_cols if ref_signs[predictors[i]] != 0]
        match = float(np.mean([np.sign(slopes_e[i]) == ref_signs[predictors[i]] for i in active])) if active else 1.0
        sign_matches.append(match)

        # Leave-one-environment-out prediction on this environment
        train_mask = ~mask
        if icp_demean:
            X_tr_dm = _demean_by_group(X[train_mask], envs[train_mask])
            y_tr_dm = _demean_by_group(y[train_mask], envs[train_mask])
            b_tr_s, _ = _solve_ls(X_tr_dm, y_tr_dm)
            ye_dm = ye - np.mean(ye)
            pred_e = (Xe - np.mean(Xe, axis=0)) @ b_tr_s
            rss_e = float(np.sum((ye_dm - pred_e) ** 2))
            tss_e = float(np.sum(ye_dm ** 2))
        else:
            b_tr, _ = _solve_ls(np.column_stack([np.ones(np.sum(train_mask)), X[train_mask]]), y[train_mask])
            pred_e = b_tr[0] + Xe @ b_tr[1:]
            rss_e = float(np.sum((ye - pred_e) ** 2))
            tss_e = float(np.sum((ye - np.mean(ye)) ** 2))
        loeo_r2 = 1.0 - rss_e / tss_e if tss_e > 0 else 0.0
        loeo_r2s.append(float(loeo_r2))

        if np.all(ses_e > 1e-12) and fit_e.rank == len(predictors) + 1:
            cov_diag = np.diag(ses_e ** 2)
            env_fits_for_q.append((slopes_e, cov_diag))

        row: dict[str, Any] = {
            "env": str(label),
            "n_obs": int(Xe.shape[0]),
            "r2": round(fit_e.r2, 4),
            "rmse": round(fit_e.rmse, 4),
            "loeo_r2": round(float(loeo_r2), 4),
            "sign_match": round(match, 4),
        }
        for i, p in enumerate(predictors):
            row[f"coef_{p}"] = round(float(slopes_e[i]), 5)
            row[f"se_{p}"] = round(float(ses_e[i]), 5)
        env_table.append(row)

    q_stat, q_p = _slope_heterogeneity(env_fits_for_q, len(predictors))
    loeo_mean = float(np.mean(loeo_r2s)) if loeo_r2s else 0.0
    loeo_min = float(np.min(loeo_r2s)) if loeo_r2s else 0.0
    sign_agreement = float(np.mean(sign_matches)) if sign_matches else 0.0

    anchor_curve: list[dict[str, Any]] = []
    sign_flip_gamma: float | None = None
    any_sig_flip_gamma: float | None = None
    base_signs = np.sign(pooled_slopes)
    sig_any_cols = [i for i in range(len(predictors)) if abs(pooled_ts[i]) >= 2.0]
    if len(groups) >= 2:
        for g in gammas:
            ar = anchor_regression(X, y, envs, gamma=g, names=predictors)
            anchor_curve.append(
                {
                    "gamma": float(g),
                    "coef": {p: round(ar.coef[i], 5) for i, p in enumerate(predictors)},
                    "rmse_in": round(ar.rmse_in, 5),
                    "worst_env_rmse": round(ar.worst_env_rmse, 5),
                }
            )
            if g > 1.0:
                cur_signs = np.sign(np.array(ar.coef, dtype=float))
                if sign_flip_gamma is None and sign_cols:
                    active_base = base_signs[sign_cols]
                    if np.any((cur_signs[sign_cols] != active_base) & (active_base != 0)):
                        sign_flip_gamma = float(g)
                if any_sig_flip_gamma is None and sig_any_cols:
                    sig_base = base_signs[sig_any_cols]
                    if np.any((cur_signs[sig_any_cols] != sig_base) & (sig_base != 0)):
                        any_sig_flip_gamma = float(g)

    icp_res = None
    if run_icp and len(predictors) <= max_icp_predictors and len(groups) >= 2:
        icp_res = icp(
            X,
            y,
            envs,
            names=predictors,
            alpha=alpha,
            min_env_size=min(min_env_obs, 3),
            demean_env=icp_demean,
        )

    break_res = None
    if time_col is not None and len(sub) >= 2 * (len(predictors) + 4):
        ordered = sub.sort_values(time_col)
        try:
            break_res = sup_wald_test(
                ordered[predictors].to_numpy(dtype=float),
                ordered[target].to_numpy(dtype=float),
                time_values=ordered[time_col].to_list(),
                trim=0.15,
            )
        except ValueError:
            break_res = None

    expected_ok = True
    if expected_signs:
        check_coefs = fe_res.coef_map() if fe_res is not None else pooled.coef_map()
        for p, sgn in expected_signs.items():
            if p in check_coefs and sgn != 0 and np.sign(check_coefs[p]) != np.sign(sgn):
                expected_ok = False

    # Transparent [0, 1] autonomy score composed from 4 equal-weight signals
    s_transfer = float(np.clip(loeo_mean / 0.5, 0.0, 1.0)) if loeo_mean > 0 else 0.0
    s_sign = float(np.clip(sign_agreement, 0.0, 1.0))
    s_heterog = float(np.clip(q_p / 0.20, 0.0, 1.0)) if len(env_fits_for_q) >= 2 else 0.5
    if break_res is not None:
        s_break = float(np.clip(break_res.pvalue / 0.20, 0.0, 1.0))
    else:
        s_break = 0.5
    if icp_res is None:
        s_icp = 0.5
    elif icp_res.status == "identified":
        s_icp = 1.0
    elif icp_res.status == "ambiguous":
        s_icp = 0.5
    else:
        s_icp = 0.0

    score_components = {
        "transfer": round(s_transfer, 4),
        "sign_stability": round(s_sign, 4),
        "slope_constancy": round(s_heterog, 4),
        "time_stability": round(s_break, 4),
        "icp_support": round(s_icp, 4),
    }
    autonomy_score = float(
        0.30 * s_transfer
        + 0.25 * s_sign
        + 0.20 * s_heterog
        + 0.10 * s_break
        + 0.15 * s_icp
    )

    if len(groups) < 2:
        verdict = "unidentified"
    elif icp_res is not None and icp_res.status == "ambiguous" and loeo_mean > 0.05 and sign_agreement >= 0.7:
        verdict = "unidentified"
    elif (
        (not expected_ok)
        or (loeo_mean <= 0.0 and sign_agreement < 0.7)
        or (icp_res is not None and icp_res.status == "rejected" and any_sig_flip_gamma is not None and any_sig_flip_gamma <= 5.0)
    ):
        verdict = "spurious"
    elif (
        q_p >= 0.05
        and sign_agreement >= 0.85
        and loeo_mean > 0.0
        and (break_res is None or break_res.pvalue >= 0.05)
        and (icp_res is None or icp_res.status != "rejected")
        and sign_flip_gamma is None
    ):
        verdict = "invariant"
    elif loeo_mean > 0.02 and sign_agreement >= 0.70 and expected_ok:
        verdict = "conditional"
    else:
        verdict = "fragile"

    return LawAudit(
        name=name or f"{target} ~ {' + '.join(predictors)}",
        target=target,
        predictors=list(predictors),
        env_col=env_col,
        n_obs=int(len(sub)),
        n_envs=int(len(groups)),
        verdict=verdict,
        autonomy_score=round(autonomy_score, 4),
        score_components=score_components,
        pooled=pooled,
        fixed_effects=fe_res,
        icp=icp_res,
        anchor_curve=anchor_curve,
        sign_flip_gamma=sign_flip_gamma,
        break_test=break_res,
        env_table=env_table,
        loeo_r2_mean=round(loeo_mean, 4),
        loeo_r2_min=round(loeo_min, 4),
        heterogeneity_q=round(q_stat, 4),
        heterogeneity_p=round(q_p, 6),
        expected_signs=dict(expected_signs or {}),
    )


def icp_robust(
    X: np.ndarray,
    y: np.ndarray,
    envs: np.ndarray,
    names: list[str] | None = None,
    alpha: float = 0.05,
    max_subset_size: int | None = None,
    min_env_size: int = 5,
    demean_env: bool = False,
    n_boot: int = 200,
    seed: int = 42,
) -> ICPResult:
    """Distribution- and dependence-robust ICP via KS test + block-bootstrap mean shift.

    Mitigates IID over-rejection in serially correlated macro panels by checking
    residual distribution equality (two-sample Kolmogorov-Smirnov across
    environment-vs-complement) and moving-block bootstrap mean invariance.
    """
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float).reshape(-1)
    env_arr = np.asarray(envs)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    n, p = X_arr.shape
    col_names = list(names) if names is not None else [f"x{i}" for i in range(p)]

    groups = _env_groups(env_arr, min_size=min_env_size)
    if len(groups) < 2:
        return ICPResult(
            predictors=col_names,
            estimate=None,
            accepted_sets=[],
            predictor_pvalues={c: 1.0 for c in col_names},
            set_pvalues={},
            n_environments=len(groups),
            alpha=alpha,
            status="rejected",
        )

    keep_mask = np.zeros(n, dtype=bool)
    for _, m in groups:
        keep_mask |= m
    X_use = X_arr[keep_mask]
    y_use = y_arr[keep_mask]
    env_use = env_arr[keep_mask]
    if demean_env:
        X_use = _demean_by_group(X_use, env_use)
        y_use = _demean_by_group(y_use, env_use)
    groups = _env_groups(env_use, min_size=min_env_size)
    m_envs = len(groups)
    rng = np.random.default_rng(seed)

    def _block_boot_mean_p(r_e: np.ndarray, r_o: np.ndarray) -> float:
        obs_diff = abs(float(np.mean(r_e) - np.mean(r_o)))
        pooled_r = np.concatenate([r_e, r_o])
        pooled_r = pooled_r - np.mean(pooled_r)
        blk = max(2, min(4, len(r_e) // 4))
        n_e, n_o = len(r_e), len(r_o)
        exceed = 0
        for _ in range(n_boot):
            def _draw(sz: int) -> np.ndarray:
                starts = rng.integers(0, max(len(pooled_r) - blk + 1, 1), size=(sz + blk - 1) // blk)
                idx = np.concatenate([np.arange(s, s + blk) for s in starts])[:sz]
                return pooled_r[idx % len(pooled_r)]
            be = _draw(n_e)
            bo = _draw(n_o)
            if abs(float(np.mean(be) - np.mean(bo))) >= obs_diff:
                exceed += 1
        return (exceed + 1.0) / (n_boot + 1.0)

    limit = p if max_subset_size is None else min(p, max_subset_size)
    set_pvalues: dict[str, float] = {}
    accepted_idx: list[tuple[int, ...]] = []
    subset_scores: list[tuple[tuple[int, ...], float]] = []

    for r in range(0, limit + 1):
        for comb in combinations(range(p), r):
            design = np.column_stack([np.ones(X_use.shape[0]), X_use[:, comb]]) if comb else np.ones((X_use.shape[0], 1))
            beta, _ = _solve_ls(design, y_use)
            resid = y_use - design @ beta
            env_ps: list[float] = []
            for _, mask in groups:
                r_e = resid[mask]
                r_o = resid[~mask]
                if len(r_e) < 3 or len(r_o) < 3:
                    continue
                p_ks = float(stats.ks_2samp(r_e, r_o).pvalue)
                p_bb = _block_boot_mean_p(r_e, r_o) if n_boot > 0 else 1.0
                env_ps.append(min(1.0, 2.0 * min(p_ks, p_bb)))
            p_set = min(1.0, m_envs * min(env_ps)) if env_ps else 1.0
            key = ",".join(col_names[i] for i in comb) if comb else "<empty>"
            set_pvalues[key] = float(p_set)
            subset_scores.append((comb, float(p_set)))
            if p_set >= alpha:
                accepted_idx.append(comb)

    pred_pvalues: dict[str, float] = {}
    for j, cname in enumerate(col_names):
        p_without = [pv for comb, pv in subset_scores if j not in comb]
        pred_pvalues[cname] = float(max(p_without)) if p_without else 0.0

    if not accepted_idx:
        return ICPResult(
            predictors=col_names,
            estimate=None,
            accepted_sets=[],
            predictor_pvalues=pred_pvalues,
            set_pvalues=set_pvalues,
            n_environments=m_envs,
            alpha=alpha,
            status="rejected",
        )

    inter = set(accepted_idx[0])
    for s in accepted_idx[1:]:
        inter &= set(s)
    est = [col_names[i] for i in sorted(inter)]
    status = "identified" if est else "ambiguous"
    return ICPResult(
        predictors=col_names,
        estimate=est,
        accepted_sets=[[col_names[i] for i in s] for s in accepted_idx],
        predictor_pvalues=pred_pvalues,
        set_pvalues=set_pvalues,
        n_environments=m_envs,
        alpha=alpha,
        status=status,
    )
