from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from constance.ols import _solve_ls


def granger_test(
    df: pd.DataFrame,
    cause: str,
    effect: str,
    time_col: str,
    max_lag: int = 4,
) -> dict[str, Any]:
    """Granger causality F-test with BIC-selected lag order."""
    work = df[[time_col, cause, effect]].dropna().sort_values(time_col).reset_index(drop=True)
    y_all = work[effect].to_numpy(dtype=float)
    x_all = work[cause].to_numpy(dtype=float)
    n = len(work)
    if n < max_lag * 3 + 12:
        return {"cause": cause, "effect": effect, "lag": 1, "f_stat": 0.0, "pvalue": 1.0, "n_obs": n, "significant_5pct": False}

    best_bic = float("inf")
    best_p = 1
    for p in range(1, max_lag + 1):
        m = n - p
        yt = y_all[p:]
        cols = [np.ones(m)] + [y_all[p - j : n - j] for j in range(1, p + 1)] + [x_all[p - j : n - j] for j in range(1, p + 1)]
        Z = np.column_stack(cols)
        b, _ = _solve_ls(Z, yt)
        rss = float(np.sum((yt - Z @ b) ** 2))
        bic = m * np.log(max(rss / m, 1e-12)) + Z.shape[1] * np.log(m)
        if bic < best_bic:
            best_bic = bic
            best_p = p

    p = best_p
    m = n - p
    yt = y_all[p:]
    Zr = np.column_stack([np.ones(m)] + [y_all[p - j : n - j] for j in range(1, p + 1)])
    Zu = np.column_stack([Zr] + [x_all[p - j : n - j] for j in range(1, p + 1)])
    br, _ = _solve_ls(Zr, yt)
    bu, _ = _solve_ls(Zu, yt)
    rss_r = float(np.sum((yt - Zr @ br) ** 2))
    rss_u = float(np.sum((yt - Zu @ bu) ** 2))
    df_d = max(m - Zu.shape[1], 1)
    f_stat = ((rss_r - rss_u) / p) / max(rss_u / df_d, 1e-12)
    f_stat = max(0.0, float(f_stat))
    pval = float(stats.f.sf(f_stat, p, df_d))
    return {
        "cause": cause,
        "effect": effect,
        "lag": p,
        "f_stat": round(f_stat, 4),
        "pvalue": round(pval, 6),
        "n_obs": int(m),
        "significant_5pct": bool(pval < 0.05),
    }


def granger_network(
    df: pd.DataFrame,
    variables: list[str],
    time_col: str,
    max_lag: int = 3,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Pairwise directed Granger-causality network across a multivariate macro series."""
    edges = []
    for a in variables:
        for b in variables:
            if a == b:
                continue
            r = granger_test(df, cause=a, effect=b, time_col=time_col, max_lag=max_lag)
            edges.append(r)
    sig = [e for e in edges if e["pvalue"] < alpha]
    sig.sort(key=lambda e: e["pvalue"])
    return {"variables": variables, "n_pairs": len(edges), "n_edges": len(sig), "edges": sig}


def _partial_corr_pvalue(data: np.ndarray, i: int, j: int, cond: tuple[int, ...]) -> tuple[float, float]:
    n = data.shape[0]
    if not cond:
        r = float(np.corrcoef(data[:, i], data[:, j])[0, 1])
    else:
        Zc = np.column_stack([np.ones(n), data[:, list(cond)]])
        bi, _ = _solve_ls(Zc, data[:, i])
        bj, _ = _solve_ls(Zc, data[:, j])
        ri = data[:, i] - Zc @ bi
        rj = data[:, j] - Zc @ bj
        denom = float(np.sqrt(max(np.sum(ri ** 2) * np.sum(rj ** 2), 1e-18)))
        r = float(np.sum(ri * rj) / denom)
    r = float(np.clip(r, -0.999999, 0.999999))
    dof = n - len(cond) - 3
    if dof <= 1:
        return r, 1.0
    z = 0.5 * np.log((1.0 + r) / (1.0 - r)) * np.sqrt(dof)
    p = float(2.0 * stats.norm.sf(abs(z)))
    return r, p


def invariant_pc_skeleton(
    df: pd.DataFrame,
    variables: list[str],
    env_col: str,
    alpha: float = 0.01,
    max_cond: int = 2,
    min_env_obs: int = 25,
) -> dict[str, Any]:
    """Fisher-z PC-lite skeleton across environments, scoring edge persistence."""
    cols = list(dict.fromkeys([env_col] + variables))
    work = df[cols].dropna().copy()
    envs = [str(e) for e, g in work.groupby(env_col) if len(g) >= min_env_obs]
    if not envs:
        return {"variables": variables, "n_envs": 0, "edges": []}

    def skeleton_for(mat: np.ndarray) -> set[tuple[str, str]]:
        p = len(variables)
        adj = {i: set(range(p)) - {i} for i in range(p)}
        for depth in range(0, max_cond + 1):
            to_drop = []
            for i in range(p):
                for j in list(adj[i]):
                    if j <= i:
                        continue
                    others = sorted(adj[i] - {j})
                    if len(others) < depth:
                        continue
                    indep = False
                    for cond in combinations(others, depth):
                        _, pv = _partial_corr_pvalue(mat, i, j, cond)
                        if pv > alpha:
                            indep = True
                            break
                    if indep:
                        to_drop.append((i, j))
            for i, j in to_drop:
                adj[i].discard(j)
                adj[j].discard(i)
        out = set()
        for i in range(p):
            for j in adj[i]:
                if i < j:
                    out.add((variables[i], variables[j]))
        return out

    per_env: dict[str, set[tuple[str, str]]] = {}
    for env in envs:
        mat = work[work[env_col].astype(str) == env][variables].to_numpy(dtype=float)
        per_env[env] = skeleton_for(mat)

    edge_rows: list[dict[str, Any]] = []
    for i in range(len(variables)):
        for j in range(i + 1, len(variables)):
            pair = (variables[i], variables[j])
            present_in = [e for e, s in per_env.items() if pair in s]
            freq = len(present_in) / len(envs)
            if freq > 0:
                edge_rows.append({
                    "a": pair[0],
                    "b": pair[1],
                    "env_freq": round(freq, 3),
                    "n_envs_present": len(present_in),
                    "invariant": bool(freq >= 0.8),
                })
    edge_rows.sort(key=lambda r: -r["env_freq"])
    return {"variables": variables, "n_envs": len(envs), "edges": edge_rows}
