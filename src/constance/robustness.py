from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd

from constance.ols import fit_ols
from constance.panel import fit_panel_fe


def benjamini_hochberg(pvalues: list[float]) -> list[float]:
    m = len(pvalues)
    if m == 0:
        return []
    order = np.argsort(pvalues)
    adj = np.empty(m, dtype=float)
    prev = 1.0
    for rank in range(m, 0, -1):
        idx = order[rank - 1]
        val = min(prev, float(pvalues[idx]) * m / rank)
        adj[idx] = val
        prev = val
    return [round(float(min(1.0, max(0.0, v))), 6) for v in adj]


def holm_bonferroni(pvalues: list[float]) -> list[float]:
    m = len(pvalues)
    if m == 0:
        return []
    order = np.argsort(pvalues)
    adj = np.empty(m, dtype=float)
    prev = 0.0
    for i, idx in enumerate(order):
        val = max(prev, float(pvalues[idx]) * (m - i))
        adj[idx] = min(1.0, val)
        prev = adj[idx]
    return [round(float(v), 6) for v in adj]


def jackknife_env_sensitivity(
    df: pd.DataFrame,
    target: str,
    predictors: list[str],
    env_col: str,
) -> dict[str, Any]:
    """Leave-one-environment-out influence on the primary slope."""
    cols = list(dict.fromkeys([target, env_col] + predictors))
    work = df[cols].dropna().copy()
    primary = predictors[0]
    base = fit_ols(work[predictors].to_numpy(dtype=float), work[target].to_numpy(dtype=float), names=predictors, cov_type="hc1")
    b0 = float(base.coef[1])

    rows: list[dict[str, Any]] = []
    for env in pd.unique(work[env_col]):
        sub = work[work[env_col] != env]
        if len(sub) < len(predictors) + 8:
            continue
        r = fit_ols(sub[predictors].to_numpy(dtype=float), sub[target].to_numpy(dtype=float), names=predictors, cov_type="hc1")
        be = float(r.coef[1])
        rows.append({
            "dropped_env": str(env),
            "coef": round(be, 5),
            "delta": round(be - b0, 5),
            "sign_flip": bool(abs(b0) > 1e-12 and abs(be) > 1e-12 and np.sign(b0) != np.sign(be)),
        })

    max_row = max(rows, key=lambda x: abs(x["delta"])) if rows else None
    return {
        "predictor": primary,
        "full_coef": round(b0, 5),
        "n_flips": sum(1 for r in rows if r["sign_flip"]),
        "max_abs_shift": round(abs(max_row["delta"]), 5) if max_row else 0.0,
        "most_influential_env": max_row["dropped_env"] if max_row else None,
        "items": rows,
    }


def spec_curve(
    df: pd.DataFrame,
    target: str,
    focus: str,
    env_col: str,
    controls: list[str] | None = None,
    time_col: str | None = None,
    winsor_levels: tuple[float, ...] = (0.0, 0.01, 0.025),
    use_entity_fe: bool = True,
) -> dict[str, Any]:
    """Specification curve across control subsets, FE choices, winsorization, and sample windows."""
    ctrls = [c for c in (controls or []) if c != focus]
    ctrl_sets: list[tuple[str, ...]] = [()]
    for r in range(1, min(len(ctrls), 3) + 1):
        ctrl_sets.extend(combinations(ctrls, r))
    if len(ctrl_sets) > 6:
        ctrl_sets = ctrl_sets[:6]

    windows: list[tuple[str, pd.DataFrame]] = [("all", df)]
    if time_col and time_col in df.columns:
        t_med = float(pd.to_numeric(df[time_col], errors="coerce").median())
        late = df[pd.to_numeric(df[time_col], errors="coerce") >= t_med]
        if len(late) >= 40:
            windows.append(("second_half", late))

    fe_modes = ["none", "entity"] if use_entity_fe else ["none"]
    specs: list[dict[str, Any]] = []

    for win_name, wdf in windows:
        for wq in winsor_levels:
            for cset in ctrl_sets:
                preds = [focus] + list(cset)
                cols = list(dict.fromkeys([target, env_col] + preds))
                sub = wdf[cols].dropna().copy()
                if len(sub) < len(preds) + 15:
                    continue
                if wq > 0.0:
                    for col in [target] + preds:
                        lo, hi = sub[col].quantile([wq, 1.0 - wq])
                        sub[col] = sub[col].clip(lo, hi)
                for fe in fe_modes:
                    try:
                        if fe == "none":
                            res = fit_ols(sub[preds].to_numpy(dtype=float), sub[target].to_numpy(dtype=float), names=preds, cov_type="hc1")
                            c = float(res.coef[1])
                            se = float(res.se[1])
                            p = float(res.pvalue[1])
                        else:
                            if sub[env_col].nunique() < 2:
                                continue
                            fres = fit_panel_fe(sub, target=target, predictors=preds, entity_col=env_col, cluster="entity")
                            c = float(fres.coef[0])
                            se = float(fres.se[0])
                            p = float(fres.pvalue[0])
                        specs.append({
                            "window": win_name,
                            "winsor": wq,
                            "fe": fe,
                            "controls": list(cset),
                            "coef": round(c, 5),
                            "se": round(se, 5),
                            "pvalue": round(p, 6),
                            "n_obs": int(len(sub)),
                        })
                    except Exception:
                        continue

    if not specs:
        return {"focus": focus, "n_specs": 0, "specs": []}

    specs.sort(key=lambda s: s["coef"])
    coefs = np.array([s["coef"] for s in specs], dtype=float)
    med = float(np.median(coefs))
    base_sign = np.sign(med) if abs(med) > 1e-12 else 1.0
    same_sign = float(np.mean(np.sign(coefs) == base_sign))
    sig_share = float(np.mean([s["pvalue"] < 0.05 for s in specs]))
    return {
        "focus": focus,
        "n_specs": len(specs),
        "median_coef": round(med, 5),
        "iqr": [round(float(np.quantile(coefs, 0.25)), 5), round(float(np.quantile(coefs, 0.75)), 5)],
        "min_coef": round(float(np.min(coefs)), 5),
        "max_coef": round(float(np.max(coefs)), 5),
        "share_same_sign": round(same_sign, 4),
        "share_sig_5pct": round(sig_share, 4),
        "specs": specs,
    }
