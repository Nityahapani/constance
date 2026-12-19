from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from constance.ols import _solve_ls


@dataclass
class PanelFEResult:
    names: list[str]
    coef: list[float]
    se: list[float]
    tstat: list[float]
    pvalue: list[float]
    cov_type: str
    twoway: bool
    n_obs: int
    n_entities: int
    n_times: int
    df_resid: int
    within_r2: float
    rmse: float

    def coef_map(self) -> dict[str, float]:
        return dict(zip(self.names, self.coef))

    def to_dict(self) -> dict[str, Any]:
        return {
            "names": self.names,
            "coef": self.coef,
            "se": self.se,
            "tstat": self.tstat,
            "pvalue": self.pvalue,
            "cov_type": self.cov_type,
            "twoway": self.twoway,
            "n_obs": self.n_obs,
            "n_entities": self.n_entities,
            "n_times": self.n_times,
            "df_resid": self.df_resid,
            "within_r2": self.within_r2,
            "rmse": self.rmse,
        }


@dataclass
class TSLSResult:
    names: list[str]
    coef: list[float]
    se: list[float]
    tstat: list[float]
    pvalue: list[float]
    n_obs: int
    first_stage_f: dict[str, float]
    sargan_stat: float | None
    sargan_pvalue: float | None
    sargan_df: int
    rmse: float

    def coef_map(self) -> dict[str, float]:
        return dict(zip(self.names, self.coef))

    def to_dict(self) -> dict[str, Any]:
        return {
            "names": self.names,
            "coef": self.coef,
            "se": self.se,
            "tstat": self.tstat,
            "pvalue": self.pvalue,
            "n_obs": self.n_obs,
            "first_stage_f": self.first_stage_f,
            "sargan_stat": self.sargan_stat,
            "sargan_pvalue": self.sargan_pvalue,
            "sargan_df": self.sargan_df,
            "rmse": self.rmse,
        }


def _group_demean(arr: np.ndarray, codes: np.ndarray, n_groups: int) -> np.ndarray:
    out = arr.copy()
    if out.ndim == 1:
        sums = np.bincount(codes, weights=out, minlength=n_groups)
        cnts = np.maximum(np.bincount(codes, minlength=n_groups), 1)
        out -= (sums / cnts)[codes]
        return out
    cnts = np.maximum(np.bincount(codes, minlength=n_groups), 1)[:, None]
    for j in range(out.shape[1]):
        sums = np.bincount(codes, weights=out[:, j], minlength=n_groups)
        out[:, j] -= (sums / cnts[:, 0])[codes]
    return out


def _twoway_demean(
    arr: np.ndarray,
    e_codes: np.ndarray,
    n_e: int,
    t_codes: np.ndarray,
    n_t: int,
    tol: float = 1e-10,
    max_iter: int = 200,
) -> np.ndarray:
    # Alternating projections handle unbalanced entity-time panels exactly.
    out = np.asarray(arr, dtype=float).copy()
    for _ in range(max_iter):
        prev = out.copy()
        out = _group_demean(out, e_codes, n_e)
        out = _group_demean(out, t_codes, n_t)
        if np.max(np.abs(out - prev)) < tol:
            break
    return out


def _cluster_meat(X: np.ndarray, resid: np.ndarray, codes: np.ndarray, n_groups: int) -> np.ndarray:
    scores = X * resid[:, None]
    k = X.shape[1]
    grouped = np.zeros((n_groups, k), dtype=float)
    np.add.at(grouped, codes, scores)
    return grouped.T @ grouped


def _driscoll_kraay_meat(X: np.ndarray, resid: np.ndarray, t_codes: np.ndarray, n_t: int, maxlags: int | None = None) -> np.ndarray:
    scores = X * resid[:, None]
    k = X.shape[1]
    by_t = np.zeros((n_t, k), dtype=float)
    np.add.at(by_t, t_codes, scores)
    lags = int(maxlags) if maxlags is not None else int(np.floor(4.0 * (n_t / 100.0) ** (2.0 / 9.0)))
    lags = max(0, min(lags, n_t - 1))
    meat = by_t.T @ by_t
    for lag in range(1, lags + 1):
        w = 1.0 - lag / (lags + 1.0)
        g = by_t[lag:].T @ by_t[:-lag]
        meat = meat + w * (g + g.T)
    return meat


def _psd_clip(mat: np.ndarray) -> np.ndarray:
    sym = 0.5 * (mat + mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.clip(eigvals, 0.0, None)
    return (eigvecs * eigvals) @ eigvecs.T


def fit_panel_fe(
    df: pd.DataFrame,
    target: str,
    predictors: list[str],
    entity_col: str,
    time_col: str | None = None,
    twoway: bool = False,
    cluster: str = "entity",
    maxlags: int | None = None,
) -> PanelFEResult:
    cols = [target, entity_col] + list(predictors)
    if time_col and time_col not in cols:
        cols.append(time_col)
    sub = df[cols].dropna().copy()
    if len(sub) < len(predictors) + 4:
        raise ValueError(f"Not enough complete observations for panel FE: {len(sub)}")

    e_codes, e_uniques = pd.factorize(sub[entity_col], sort=True)
    n_e = len(e_uniques)
    if time_col is not None:
        t_codes, t_uniques = pd.factorize(sub[time_col], sort=True)
        n_t = len(t_uniques)
    else:
        t_codes = np.zeros(len(sub), dtype=int)
        n_t = 1

    use_twoway = bool(twoway and time_col is not None and n_t >= 2)
    X_raw = sub[predictors].to_numpy(dtype=float)
    y_raw = sub[target].to_numpy(dtype=float)

    if use_twoway:
        X = _twoway_demean(X_raw, e_codes, n_e, t_codes, n_t)
        y = _twoway_demean(y_raw, e_codes, n_e, t_codes, n_t)
        absorbed = n_e + n_t - 1
    else:
        X = _group_demean(X_raw, e_codes, n_e)
        y = _group_demean(y_raw, e_codes, n_e)
        absorbed = n_e

    n, k = X.shape
    beta, rank = _solve_ls(X, y)
    resid = y - X @ beta
    rss = float(resid @ resid)
    tss = float(y @ y)
    within_r2 = 1.0 - rss / tss if tss > 0 else 0.0
    df_resid = max(n - rank - absorbed, 1)
    bread = np.linalg.pinv(X.T @ X)

    cl = cluster.lower()
    if cl == "entity":
        scale = (n_e / max(n_e - 1, 1)) * ((n - 1) / max(n - rank - absorbed, 1))
        meat = _cluster_meat(X, resid, e_codes, n_e)
        cov = scale * (bread @ meat @ bread)
        df_t = max(n_e - 1, 1)
    elif cl == "time":
        if time_col is None or n_t < 2:
            raise ValueError("time_col with >=2 periods required for time clustering")
        scale = (n_t / max(n_t - 1, 1)) * ((n - 1) / max(n - rank - absorbed, 1))
        meat = _cluster_meat(X, resid, t_codes, n_t)
        cov = scale * (bread @ meat @ bread)
        df_t = max(n_t - 1, 1)
    elif cl == "twoway":
        if time_col is None or n_t < 2:
            raise ValueError("time_col with >=2 periods required for twoway clustering")
        # Cameron, Gelbach & Miller (2011): V_e + V_t - V_et
        et_codes, et_uniques = pd.factorize(pd.Series(e_codes.astype(str) + "_" + t_codes.astype(str)), sort=True)
        n_et = len(et_uniques)
        me = _cluster_meat(X, resid, e_codes, n_e) * (n_e / max(n_e - 1, 1))
        mt = _cluster_meat(X, resid, t_codes, n_t) * (n_t / max(n_t - 1, 1))
        met = _cluster_meat(X, resid, et_codes, n_et) * (n_et / max(n_et - 1, 1))
        scale = (n - 1) / max(n - rank - absorbed, 1)
        cov = _psd_clip(scale * (bread @ (me + mt - met) @ bread))
        df_t = max(min(n_e, n_t) - 1, 1)
    elif cl in ("driscoll_kraay", "dk"):
        if time_col is None or n_t < 3:
            raise ValueError("time_col with >=3 periods required for Driscoll-Kraay SEs")
        meat = _driscoll_kraay_meat(X, resid, t_codes, n_t, maxlags=maxlags)
        scale = n_t / max(n_t - 1, 1)
        cov = scale * (bread @ meat @ bread)
        df_t = max(n_t - 1, 1)
    elif cl == "hc1":
        meat = (X * (resid[:, None] ** 2)).T @ X
        scale = n / df_resid
        cov = scale * (bread @ meat @ bread)
        df_t = df_resid
    else:
        raise ValueError(f"Unsupported cluster type: {cluster!r}")

    se = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    tstat = np.zeros_like(beta)
    pval = np.ones_like(beta)
    nz = se > 0
    tstat[nz] = beta[nz] / se[nz]
    pval[nz] = 2.0 * stats.t.sf(np.abs(tstat[nz]), df=df_t)

    return PanelFEResult(
        names=list(predictors),
        coef=[float(v) for v in beta],
        se=[float(v) for v in se],
        tstat=[float(v) for v in tstat],
        pvalue=[float(v) for v in pval],
        cov_type=cl,
        twoway=use_twoway,
        n_obs=int(n),
        n_entities=int(n_e),
        n_times=int(n_t),
        df_resid=int(df_resid),
        within_r2=round(float(within_r2), 6),
        rmse=float(np.sqrt(rss / max(n, 1))),
    )


def wild_cluster_bootstrap(
    X: np.ndarray,
    y: np.ndarray,
    clusters: np.ndarray,
    n_boot: int = 999,
    seed: int = 42,
    add_intercept: bool = True,
    weights: str = "webb",
) -> dict[str, Any]:
    # Null-imposed wild cluster bootstrap (Webb 6-point distribution for small G).
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float).reshape(-1)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    design = np.column_stack([np.ones(X_arr.shape[0]), X_arr]) if add_intercept else X_arr
    c_codes, c_uniques = pd.factorize(clusters, sort=True)
    n_g = len(c_uniques)
    n, k = design.shape
    if n_g < 2:
        raise ValueError("Need at least 2 clusters for wild cluster bootstrap")

    beta, _ = _solve_ls(design, y_arr)
    resid = y_arr - design @ beta
    bread = np.linalg.pinv(design.T @ design)
    scale = (n_g / max(n_g - 1, 1)) * ((n - 1) / max(n - k, 1))
    cov = scale * (bread @ _cluster_meat(design, resid, c_codes, n_g) @ bread)
    se = np.sqrt(np.clip(np.diag(cov), 1e-18, None))
    t_obs = beta / se

    if weights == "webb":
        pool = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])
    elif weights == "rademacher":
        pool = np.array([-1.0, 1.0])
    else:
        raise ValueError(f"Unsupported weight type: {weights!r}")

    rng = np.random.default_rng(seed)
    pvals = []
    start_j = 1 if add_intercept else 0
    for j in range(start_j, k):
        keep = [idx for idx in range(k) if idx != j]
        Xr = design[:, keep]
        b_r, _ = _solve_ls(Xr, y_arr)
        y_fit_r = Xr @ b_r
        e_r = y_arr - y_fit_r

        exceed = 0
        for _ in range(n_boot):
            w_g = rng.choice(pool, size=n_g)
            y_star = y_fit_r + e_r * w_g[c_codes]
            b_star, _ = _solve_ls(design, y_star)
            r_star = y_star - design @ b_star
            cov_s = scale * (bread @ _cluster_meat(design, r_star, c_codes, n_g) @ bread)
            se_s = np.sqrt(max(float(cov_s[j, j]), 1e-18))
            if abs(b_star[j] / se_s) >= abs(t_obs[j]):
                exceed += 1
        pvals.append(float((exceed + 1) / (n_boot + 1)))

    return {
        "n_clusters": int(n_g),
        "n_boot": int(n_boot),
        "weights": weights,
        "coef": [float(v) for v in beta[start_j:]],
        "tstat": [float(v) for v in t_obs[start_j:]],
        "pvalue": pvals,
    }


def fit_2sls(
    X_endog: np.ndarray,
    Z_excl: np.ndarray,
    y: np.ndarray,
    X_exog: np.ndarray | None = None,
    names_endog: list[str] | None = None,
    names_exog: list[str] | None = None,
    add_intercept: bool = True,
) -> TSLSResult:
    Xe = np.asarray(X_endog, dtype=float)
    Ze = np.asarray(Z_excl, dtype=float)
    y_arr = np.asarray(y, dtype=float).reshape(-1)
    if Xe.ndim == 1:
        Xe = Xe[:, None]
    if Ze.ndim == 1:
        Ze = Ze[:, None]
    n = y_arr.shape[0]
    m_endog = Xe.shape[1]
    m_excl = Ze.shape[1]
    if m_excl < m_endog:
        raise ValueError("Underidentified: fewer excluded instruments than endogenous regressors")

    en_names = list(names_endog) if names_endog is not None else [f"endog_{i}" for i in range(m_endog)]
    parts_x = []
    parts_z = []
    full_names = []
    if add_intercept:
        ones = np.ones((n, 1), dtype=float)
        parts_x.append(ones)
        parts_z.append(ones)
        full_names.append("intercept")

    if X_exog is not None and np.asarray(X_exog).size > 0:
        Xo = np.asarray(X_exog, dtype=float)
        if Xo.ndim == 1:
            Xo = Xo[:, None]
        ex_names = list(names_exog) if names_exog is not None else [f"exog_{i}" for i in range(Xo.shape[1])]
        parts_x.append(Xo)
        parts_z.append(Xo)
        full_names.extend(ex_names)
    else:
        Xo = None

    parts_x.append(Xe)
    parts_z.append(Ze)
    full_names.extend(en_names)

    X_full = np.hstack(parts_x)
    Z_full = np.hstack(parts_z)

    # First-stage F-stat for excluded instruments on each endogenous column
    first_stage_f: dict[str, float] = {}
    X_hat_endog = np.empty_like(Xe)
    Z_base = np.hstack(parts_z[:-1]) if len(parts_z) > 1 else None
    for j in range(m_endog):
        target_e = Xe[:, j]
        b_full, _ = _solve_ls(Z_full, target_e)
        pred = Z_full @ b_full
        X_hat_endog[:, j] = pred
        rss_u = float(np.sum((target_e - pred) ** 2))
        if Z_base is not None:
            b_res, _ = _solve_ls(Z_base, target_e)
            rss_r = float(np.sum((target_e - Z_base @ b_res) ** 2))
        else:
            rss_r = float(np.sum(target_e ** 2))
        df2 = max(n - Z_full.shape[1], 1)
        f_val = ((rss_r - rss_u) / max(m_excl, 1)) / max(rss_u / df2, 1e-18)
        first_stage_f[en_names[j]] = round(float(max(f_val, 0.0)), 4)

    X_hat_parts = list(parts_x[:-1]) + [X_hat_endog]
    X_hat = np.hstack(X_hat_parts)
    beta, rank = _solve_ls(X_hat, y_arr)

    # Use actual X_full (not X_hat) for structural residuals and HC1 covariance.
    resid = y_arr - X_full @ beta
    rss = float(resid @ resid)
    df_resid = max(n - rank, 1)
    bread = np.linalg.pinv(X_hat.T @ X_hat)
    meat = (X_hat * (resid[:, None] ** 2)).T @ X_hat
    scale = n / df_resid
    cov = scale * (bread @ meat @ bread)
    se = np.sqrt(np.clip(np.diag(cov), 0.0, None))

    tstat = np.zeros_like(beta)
    pval = np.ones_like(beta)
    nz = se > 0
    tstat[nz] = beta[nz] / se[nz]
    pval[nz] = 2.0 * stats.t.sf(np.abs(tstat[nz]), df=df_resid)

    sargan_df = m_excl - m_endog
    sargan_stat = None
    sargan_p = None
    if sargan_df > 0 and rss > 0:
        b_s, _ = _solve_ls(Z_full, resid)
        tss_r = float(np.sum((resid - np.mean(resid)) ** 2))
        rss_s = float(np.sum((resid - Z_full @ b_s) ** 2))
        r2_s = max(0.0, 1.0 - rss_s / max(tss_r, 1e-18))
        sargan_stat = round(float(n * r2_s), 4)
        sargan_p = round(float(stats.chi2.sf(sargan_stat, df=sargan_df)), 6)

    return TSLSResult(
        names=full_names,
        coef=[float(v) for v in beta],
        se=[float(v) for v in se],
        tstat=[float(v) for v in tstat],
        pvalue=[float(v) for v in pval],
        n_obs=int(n),
        first_stage_f=first_stage_f,
        sargan_stat=sargan_stat,
        sargan_pvalue=sargan_p,
        sargan_df=int(sargan_df),
        rmse=float(np.sqrt(rss / max(n, 1))),
    )


def fit_cce(
    df: pd.DataFrame,
    target: str,
    predictors: list[str],
    entity_col: str,
    time_col: str,
    cluster: str = "driscoll_kraay",
    maxlags: int | None = None,
) -> dict[str, Any]:
    """Pesaran (2006) Common Correlated Effects Pooled (CCEP) estimator.

    For each entity i, projects out entity-specific loadings on (1, y_bar_t, X_bar_t)
    (leave-one-out cross-sectional time averages) via Frisch-Waugh-Lovell, then
    pools the residualized data with Driscoll-Kraay (or entity/time/hc1) SEs.
    """
    cols = list(dict.fromkeys([target, entity_col, time_col] + list(predictors)))
    work = df[cols].dropna().copy()
    y_cnt = work.groupby(time_col)[target].transform("count")
    work = work[y_cnt >= 2].copy()
    y_cnt = work.groupby(time_col)[target].transform("count")

    cs_cols: list[str] = []
    work["_cs_y"] = (work.groupby(time_col)[target].transform("sum") - work[target]) / (y_cnt - 1)
    cs_cols.append("_cs_y")
    for p in predictors:
        cname = f"_cs_{p}"
        work[cname] = (work.groupby(time_col)[p].transform("sum") - work[p]) / (y_cnt - 1)
        cs_cols.append(cname)

    min_t = len(cs_cols) + len(predictors) + 2
    # Project out (1, cs_y, cs_x...) separately per entity so heterogeneous loadings vanish
    y_til_parts: list[np.ndarray] = []
    X_til_parts: list[np.ndarray] = []
    t_parts: list[np.ndarray] = []
    e_parts: list[np.ndarray] = []
    kept_entities = 0

    for eid, grp in work.groupby(entity_col, sort=True):
        if len(grp) < min_t:
            continue
        Z = np.column_stack([np.ones(len(grp)), grp[cs_cols].to_numpy(dtype=float)])
        yi = grp[target].to_numpy(dtype=float)
        Xi = grp[predictors].to_numpy(dtype=float)
        # FWL residualization against unit-specific factor proxy Z
        bz_y, _ = _solve_ls(Z, yi)
        y_res = yi - Z @ bz_y
        X_res = np.empty_like(Xi)
        for j in range(Xi.shape[1]):
            bz_x, _ = _solve_ls(Z, Xi[:, j])
            X_res[:, j] = Xi[:, j] - Z @ bz_x
        y_til_parts.append(y_res)
        X_til_parts.append(X_res)
        t_parts.append(grp[time_col].to_numpy())
        e_parts.append(np.full(len(grp), eid))
        kept_entities += 1

    if kept_entities < 2:
        raise ValueError(f"CCE needs >=2 entities with >= {min_t} complete time periods each.")

    y_all = np.concatenate(y_til_parts)
    X_all = np.vstack(X_til_parts)
    t_all = np.concatenate(t_parts)
    e_all = np.concatenate(e_parts)
    n, k = X_all.shape
    beta, rank = _solve_ls(X_all, y_all)
    resid = y_all - X_all @ beta
    rss = float(resid @ resid)
    tss = float(y_all @ y_all)
    within_r2 = 1.0 - rss / tss if tss > 0 else 0.0
    absorbed = kept_entities * (1 + len(cs_cols))
    df_resid = max(n - rank - absorbed, 1)
    bread = np.linalg.pinv(X_all.T @ X_all)

    t_codes, t_uniques = pd.factorize(t_all, sort=True)
    e_codes, e_uniques = pd.factorize(e_all, sort=True)
    n_t, n_e = len(t_uniques), len(e_uniques)
    cl = cluster.lower()
    if cl in ("driscoll_kraay", "dk") and n_t >= 3:
        meat = _driscoll_kraay_meat(X_all, resid, t_codes, n_t, maxlags=maxlags)
        cov = (n_t / max(n_t - 1, 1)) * (bread @ meat @ bread)
        df_t = max(n_t - 1, 1)
    elif cl == "entity":
        meat = _cluster_meat(X_all, resid, e_codes, n_e)
        cov = (n_e / max(n_e - 1, 1)) * ((n - 1) / df_resid) * (bread @ meat @ bread)
        df_t = max(n_e - 1, 1)
    else:
        meat = (X_all * (resid[:, None] ** 2)).T @ X_all
        cov = (n / df_resid) * (bread @ meat @ bread)
        df_t = df_resid

    se = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    tstat = np.zeros_like(beta)
    pval = np.ones_like(beta)
    nz = se > 0
    tstat[nz] = beta[nz] / se[nz]
    pval[nz] = 2.0 * stats.t.sf(np.abs(tstat[nz]), df=df_t)

    return {
        "names": list(predictors),
        "coef": [round(float(v), 6) for v in beta],
        "se": [round(float(v), 6) for v in se],
        "tstat": [round(float(v), 4) for v in tstat],
        "pvalue": [round(float(v), 6) for v in pval],
        "cov_type": cl,
        "n_obs": int(n),
        "n_entities": int(kept_entities),
        "n_times": int(n_t),
        "within_r2": round(float(within_r2), 6),
        "rmse": round(float(np.sqrt(rss / max(n, 1))), 6),
    }


def fit_ccemg(
    df: pd.DataFrame,
    target: str,
    predictors: list[str],
    entity_col: str,
    time_col: str,
) -> dict[str, Any]:
    """Pesaran (2006) Common Correlated Effects Mean-Group (CCEMG) estimator.

    Allows heterogeneous slope parameters beta_i across entities while projecting
    out entity-specific loadings on leave-one-out cross-sectional time averages.
    """
    cols = list(dict.fromkeys([target, entity_col, time_col] + list(predictors)))
    work = df[cols].dropna().copy()
    y_cnt = work.groupby(time_col)[target].transform("count")
    work = work[y_cnt >= 2].copy()
    y_cnt = work.groupby(time_col)[target].transform("count")

    cs_cols: list[str] = []
    work["_cs_y"] = (work.groupby(time_col)[target].transform("sum") - work[target]) / (y_cnt - 1)
    cs_cols.append("_cs_y")
    for p in predictors:
        cname = f"_cs_{p}"
        work[cname] = (work.groupby(time_col)[p].transform("sum") - work[p]) / (y_cnt - 1)
        cs_cols.append(cname)

    min_t = len(cs_cols) + len(predictors) + 3
    betas: list[np.ndarray] = []
    for _, grp in work.groupby(entity_col, sort=True):
        if len(grp) < min_t:
            continue
        Z = np.column_stack([np.ones(len(grp)), grp[cs_cols].to_numpy(dtype=float)])
        yi = grp[target].to_numpy(dtype=float)
        Xi = grp[predictors].to_numpy(dtype=float)
        bz_y, _ = _solve_ls(Z, yi)
        y_res = yi - Z @ bz_y
        X_res = np.empty_like(Xi)
        for j in range(Xi.shape[1]):
            bz_x, _ = _solve_ls(Z, Xi[:, j])
            X_res[:, j] = Xi[:, j] - Z @ bz_x
        if np.min(np.std(X_res, axis=0)) < 1e-10:
            continue
        bi, _ = _solve_ls(X_res, y_res)
        if np.all(np.isfinite(bi)):
            betas.append(bi)

    n_e = len(betas)
    if n_e < 2:
        raise ValueError(f"CCEMG needs >=2 entities with >= {min_t} complete periods each.")

    mat = np.vstack(betas)
    b_mg = np.mean(mat, axis=0)
    # Pesaran (2006) Eq. (58) nonparametric MG covariance estimator
    diff = mat - b_mg
    var_mg = np.sum(diff ** 2, axis=0) / (n_e * (n_e - 1))
    se_mg = np.sqrt(np.clip(var_mg, 0.0, None))
    tstat = np.where(se_mg > 1e-12, b_mg / np.where(se_mg > 1e-12, se_mg, 1.0), 0.0)
    pval = 2.0 * stats.t.sf(np.abs(tstat), df=max(n_e - 1, 1))
    slope_sd = np.std(mat, axis=0, ddof=1)
    return {
        "names": list(predictors),
        "coef": [round(float(v), 6) for v in b_mg],
        "se": [round(float(v), 6) for v in se_mg],
        "tstat": [round(float(v), 4) for v in tstat],
        "pvalue": [round(float(v), 6) for v in pval],
        "slope_std_across_entities": [round(float(v), 6) for v in slope_sd],
        "n_entities": int(n_e),
        "estimator": "ccemg",
    }
