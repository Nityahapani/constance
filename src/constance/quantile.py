from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linprog


def fit_quantile(
    X: np.ndarray,
    y: np.ndarray,
    tau: float = 0.5,
    names: list[str] | None = None,
    n_boot: int = 80,
    seed: int = 42,
) -> dict[str, Any]:
    """Exact linear-programming quantile regression via HiGHS with bootstrap SEs."""
    if not (0.0 < tau < 1.0):
        raise ValueError("tau must lie in (0, 1)")
    n, p = X.shape
    Z = np.column_stack([np.ones(n), X])
    col_names = ["intercept"] + (list(names) if names else [f"x{i}" for i in range(p)])

    def _solve_lp(Zm: np.ndarray, ym: np.ndarray) -> np.ndarray:
        nm, pm = Zm.shape
        # Decision vector: [b+, b-, u+, u-]
        c = np.concatenate([
            np.zeros(2 * pm),
            tau * np.ones(nm),
            (1.0 - tau) * np.ones(nm),
        ])
        A_eq = np.hstack([Zm, -Zm, np.eye(nm), -np.eye(nm)])
        res = linprog(c, A_eq=A_eq, b_eq=ym, bounds=(0.0, None), method="highs")
        if not res.success:
            raise RuntimeError(f"quantile LP failed: {res.message}")
        sol = res.x
        return sol[:pm] - sol[pm:2 * pm]

    beta = _solve_lp(Z, y)
    se = np.zeros(p + 1, dtype=float)
    if n_boot > 0 and n >= p + 5:
        rng = np.random.default_rng(seed)
        boots = []
        for _ in range(n_boot):
            idx = rng.integers(0, n, size=n)
            try:
                boots.append(_solve_lp(Z[idx], y[idx]))
            except RuntimeError:
                continue
        if len(boots) >= 10:
            se = np.std(np.vstack(boots), axis=0, ddof=1)

    return {
        "tau": float(tau),
        "names": col_names,
        "coef": [round(float(v), 5) for v in beta],
        "se": [round(float(v), 5) for v in se],
        "n_obs": int(n),
    }


def quantile_invariance_profile(
    df: pd.DataFrame,
    target: str,
    predictors: list[str],
    env_col: str,
    taus: tuple[float, ...] = (0.10, 0.25, 0.50, 0.75, 0.90),
    min_env_obs: int = 30,
    max_env_rows: int = 600,
    n_boot: int = 30,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare quantile slopes across environments to detect tail-only invariance failures."""
    cols = list(dict.fromkeys([target, env_col] + predictors))
    work = df[cols].dropna().copy()
    primary = predictors[0]
    rng = np.random.default_rng(seed)

    env_profiles: dict[str, dict[str, float]] = {}
    for env, grp in work.groupby(env_col):
        if len(grp) < min_env_obs:
            continue
        if len(grp) > max_env_rows:
            idx = rng.choice(len(grp), size=max_env_rows, replace=False)
            grp = grp.iloc[idx]
        X = grp[predictors].to_numpy(dtype=float)
        y = grp[target].to_numpy(dtype=float)
        env_map: dict[str, float] = {}
        for tau in taus:
            try:
                fit = fit_quantile(X, y, tau=tau, names=predictors, n_boot=0)
                env_map[f"{tau:.2f}"] = fit["coef"][1]
            except RuntimeError:
                continue
        if env_map:
            env_profiles[str(env)] = env_map

    spread_by_tau: dict[str, dict[str, float]] = {}
    for tau in taus:
        tk = f"{tau:.2f}"
        vals = [m[tk] for m in env_profiles.values() if tk in m]
        if len(vals) >= 2:
            spread_by_tau[tk] = {
                "mean": round(float(np.mean(vals)), 5),
                "std": round(float(np.std(vals, ddof=1)), 5),
                "range": round(float(np.max(vals) - np.min(vals)), 5),
                "sign_consistent": bool(all(v >= 0 for v in vals) or all(v <= 0 for v in vals)),
            }

    med_std = spread_by_tau.get("0.50", {}).get("std", 0.0)
    tail_stds = [spread_by_tau[k]["std"] for k in ("0.10", "0.90") if k in spread_by_tau]
    tail_ratio = (max(tail_stds) / max(med_std, 1e-6)) if tail_stds else 1.0

    # Pooled quantile curve for quick reference
    pool_grp = work if len(work) <= 1500 else work.iloc[rng.choice(len(work), size=1500, replace=False)]
    pooled_curve = []
    Xp = pool_grp[predictors].to_numpy(dtype=float)
    yp = pool_grp[target].to_numpy(dtype=float)
    for tau in taus:
        fit = fit_quantile(Xp, yp, tau=tau, names=predictors, n_boot=n_boot, seed=seed)
        pooled_curve.append({
            "tau": tau,
            "coef": fit["coef"][1],
            "se": fit["se"][1],
        })

    return {
        "predictor": primary,
        "taus": list(taus),
        "n_envs": len(env_profiles),
        "env_profiles": env_profiles,
        "spread_by_tau": spread_by_tau,
        "pooled_curve": pooled_curve,
        "tail_instability_ratio": round(float(tail_ratio), 3),
        "tail_warning": bool(tail_ratio >= 2.0),
    }
