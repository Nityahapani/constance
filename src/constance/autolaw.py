from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
import sympy as sp

from constance.ols import _solve_ls
from constance.types import DiscoveredLaw


def _signed_log1p(v: np.ndarray) -> np.ndarray:
    return np.sign(v) * np.log1p(np.abs(v))


def add_time_transforms(
    df: pd.DataFrame,
    time_col: str,
    cols: list[str],
    entity_col: str | None = None,
    lags: tuple[int, ...] = (1,),
    diffs: bool = False,
) -> tuple[pd.DataFrame, list[str]]:
    out = df.copy()
    new_cols: list[str] = []
    if entity_col is not None:
        out = out.sort_values([entity_col, time_col]).reset_index(drop=True)
        grp = out.groupby(entity_col)
        for col in cols:
            for lag in lags:
                name = f"lag{lag}_{col}"
                out[name] = grp[col].shift(lag)
                new_cols.append(name)
            if diffs:
                name = f"d_{col}"
                out[name] = grp[col].diff()
                new_cols.append(name)
    else:
        out = out.sort_values(time_col).reset_index(drop=True)
        for col in cols:
            for lag in lags:
                name = f"lag{lag}_{col}"
                out[name] = out[col].shift(lag)
                new_cols.append(name)
            if diffs:
                name = f"d_{col}"
                out[name] = out[col].diff()
                new_cols.append(name)
    return out, new_cols


def build_candidate_frame(
    df: pd.DataFrame,
    predictors: list[str],
    include_interactions: bool = True,
    include_ratios: bool = False,
    include_logs: bool = False,
    include_hinges: bool = False,
    hinge_quantiles: tuple[float, ...] = (0.5,),
    ratio_scales: dict[str, float] | None = None,
    hinge_knots: dict[str, float] | None = None,
) -> tuple[pd.DataFrame, dict[str, float], dict[str, float]]:
    out = pd.DataFrame(index=df.index)
    scales: dict[str, float] = dict(ratio_scales or {})
    knots: dict[str, float] = dict(hinge_knots or {})

    for col in predictors:
        vals = df[col].to_numpy(dtype=float)
        out[col] = vals
        if include_logs:
            out[f"slog({col})"] = _signed_log1p(vals)
        if include_hinges:
            for q in hinge_quantiles:
                kname = f"knot:{col}:{q:.2f}"
                if kname not in knots:
                    knots[kname] = float(np.nanquantile(vals, q))
                kv = knots[kname]
                out[f"hinge({col}-{kv:.3g})"] = np.maximum(0.0, vals - kv)

    if include_interactions:
        for a, b in combinations(predictors, 2):
            out[f"{a}*{b}"] = df[a].to_numpy(dtype=float) * df[b].to_numpy(dtype=float)

    if include_ratios:
        for a, b in combinations(predictors, 2):
            va = df[a].to_numpy(dtype=float)
            vb = df[b].to_numpy(dtype=float)
            key = f"scale:{b}"
            if key not in scales:
                med = float(np.nanmedian(np.abs(vb)))
                scales[key] = med if np.isfinite(med) and med > 1e-6 else 1.0
            s = scales[key]
            out[f"{a}/(|{b}|+{s:.3g})"] = va / (np.abs(vb) + s)

    return out, scales, knots


def _format_expression(intercept: float, coef_map: dict[str, float], digits: int = 4) -> str:
    parts = [f"{intercept:.{digits}g}"]
    for name, c in coef_map.items():
        if abs(c) < 1e-12:
            continue
        sign = " + " if c >= 0 else " - "
        parts.append(f"{sign}{abs(c):.{digits}g}*({name})")
    return "".join(parts)


def check_scale_invariance(
    df: pd.DataFrame,
    target: str,
    terms: list[str],
    scale_factor: float = 10.0,
) -> bool:
    sub = df[[target] + terms].dropna()
    if len(sub) < len(terms) + 3:
        return False
    X = sub[terms].to_numpy(dtype=float)
    y = sub[target].to_numpy(dtype=float)
    D1 = np.column_stack([np.ones(X.shape[0]), X])
    b1, _ = _solve_ls(D1, y)
    p1 = D1 @ b1

    X_scaled = X * scale_factor
    D2 = np.column_stack([np.ones(X.shape[0]), X_scaled])
    b2, _ = _solve_ls(D2, y)
    p2 = D2 @ b2
    return bool(np.allclose(p1, p2, rtol=1e-6, atol=1e-6))


def check_unit_tags(terms: list[str], units: dict[str, str]) -> dict[str, Any]:
    known = {t: units[t] for t in terms if t in units}
    unique_units = sorted(set(known.values()))
    return {
        "term_units": known,
        "distinct_units": unique_units,
        "homogeneous": len(unique_units) <= 1,
    }


def _evaluate_subset(
    X_all: np.ndarray,
    y_all: np.ndarray,
    env_masks: list[np.ndarray],
    idx: tuple[int, ...],
    env_var_penalty: float,
    worst_env_penalty: float,
    complexity_penalty: float,
) -> tuple[float, float, float, float, float, np.ndarray]:
    Xs = X_all[:, idx]
    design = np.column_stack([np.ones(X_all.shape[0]), Xs])
    beta_pool, _ = _solve_ls(design, y_all)

    env_mses: list[float] = []
    env_betas: list[np.ndarray] = []
    stds = np.std(Xs, axis=0)
    stds = np.where(stds > 1e-12, stds, 1.0)

    for mask in env_masks:
        Xe = Xs[mask]
        ye = y_all[mask]
        de = design[mask]
        if len(env_masks) >= 2:
            train_m = ~mask
            b_tr, _ = _solve_ls(design[train_m], y_all[train_m])
            loeo_resid = ye - de @ b_tr
            env_mses.append(float(np.mean(loeo_resid ** 2)))
        else:
            resid = ye - de @ beta_pool
            env_mses.append(float(np.mean(resid ** 2)))
        if Xe.shape[0] > len(idx) + 2:
            be, _ = _solve_ls(de, ye)
            env_betas.append(be[1:] * stds)

    mean_mse = float(np.mean(env_mses))
    worst_mse = float(np.max(env_mses))
    excess = max(0.0, worst_mse - mean_mse)

    if len(env_betas) >= 2:
        mat = np.vstack(env_betas)
        disp = float(np.mean(np.var(mat, axis=0)))
    else:
        disp = 0.0

    y_var = float(np.var(y_all))
    norm = y_var if y_var > 1e-12 else 1.0
    obj = (
        mean_mse / norm
        + worst_env_penalty * (excess / norm)
        + env_var_penalty * (disp / norm)
        + complexity_penalty * len(idx)
    )
    return (
        float(obj),
        float(np.sqrt(mean_mse)),
        float(np.sqrt(worst_mse)),
        disp,
        float(beta_pool[0]),
        beta_pool[1:],
    )


def _pareto_frontier(laws: list[DiscoveredLaw]) -> list[DiscoveredLaw]:
    by_size: dict[int, DiscoveredLaw] = {}
    for law in laws:
        cur = by_size.get(law.complexity)
        if cur is None or law.objective < cur.objective:
            by_size[law.complexity] = law
    ordered = [by_size[k] for k in sorted(by_size)]
    frontier: list[DiscoveredLaw] = []
    best_rmse = np.inf
    for law in ordered:
        if law.worst_env_rmse < best_rmse - 1e-9:
            frontier.append(law)
            best_rmse = law.worst_env_rmse
    return frontier


def discover_laws(
    df: pd.DataFrame,
    target: str,
    predictors: list[str],
    env_col: str,
    holdout_envs: list[Any] | None = None,
    max_terms: int = 3,
    include_interactions: bool = False,
    include_ratios: bool = False,
    include_logs: bool = False,
    include_hinges: bool = False,
    hinge_quantiles: tuple[float, ...] = (0.5,),
    env_var_penalty: float = 0.5,
    worst_env_penalty: float = 0.5,
    complexity_penalty: float = 0.02,
    max_candidates: int = 16,
    min_env_obs: int = 6,
    beam_width: int = 20,
    units: dict[str, str] | None = None,
    n_bootstrap: int = 0,
    seed: int = 42,
) -> dict[str, Any]:
    cols = list(dict.fromkeys([target, env_col] + list(predictors)))
    clean = df[cols].dropna().copy()
    if holdout_envs:
        hold_set = set(holdout_envs)
        train_df = clean[~clean[env_col].isin(hold_set)].copy()
        test_df = clean[clean[env_col].isin(hold_set)].copy()
    else:
        train_df = clean
        test_df = None

    cand_train, scales, knots = build_candidate_frame(
        train_df,
        predictors,
        include_interactions=include_interactions,
        include_ratios=include_ratios,
        include_logs=include_logs,
        include_hinges=include_hinges,
        hinge_quantiles=hinge_quantiles,
    )
    cand_cols = [c for c in cand_train.columns if np.all(np.isfinite(cand_train[c].to_numpy(dtype=float)))]
    cand_cols = [c for c in cand_cols if float(np.std(cand_train[c].to_numpy(dtype=float))) > 1e-12]

    if len(cand_cols) > max_candidates:
        y_tr_tmp = train_df[target].to_numpy(dtype=float)
        scored = []
        for c in cand_cols:
            v = cand_train[c].to_numpy(dtype=float)
            corr = abs(float(np.corrcoef(v, y_tr_tmp)[0, 1]))
            scored.append((corr if np.isfinite(corr) else 0.0, c))
        scored.sort(reverse=True)
        keep = set(predictors) & set(cand_cols)
        for _, c in scored:
            if len(keep) >= max_candidates:
                break
            keep.add(c)
        cand_cols = [c for c in cand_cols if c in keep]

    X_tr = cand_train[cand_cols].to_numpy(dtype=float)
    y_tr = train_df[target].to_numpy(dtype=float)
    envs_tr = train_df[env_col].to_numpy()

    env_masks = []
    for label in pd.unique(pd.Series(envs_tr)):
        m = envs_tr == label
        if int(np.sum(m)) >= min_env_obs:
            env_masks.append(m)
    if not env_masks:
        env_masks = [np.ones(len(train_df), dtype=bool)]

    total_exact = sum(len(list(combinations(range(len(cand_cols)), r))) for r in range(1, min(max_terms, len(cand_cols)) + 1))
    if total_exact <= 600:
        subsets = [
            comb
            for r in range(1, min(max_terms, len(cand_cols)) + 1)
            for comb in combinations(range(len(cand_cols)), r)
        ]
    else:
        subsets_set: set[tuple[int, ...]] = {(i,) for i in range(len(cand_cols))}
        frontier_idx: list[tuple[float, tuple[int, ...]]] = []
        for i in range(len(cand_cols)):
            obj = _evaluate_subset(X_tr, y_tr, env_masks, (i,), env_var_penalty, worst_env_penalty, complexity_penalty)[0]
            frontier_idx.append((obj, (i,)))
        frontier_idx.sort(key=lambda x: x[0])
        beam = [c for _, c in frontier_idx[:beam_width]]
        for _ in range(2, min(max_terms, len(cand_cols)) + 1):
            next_cands: list[tuple[float, tuple[int, ...]]] = []
            seen: set[tuple[int, ...]] = set()
            for base in beam:
                for j in range(len(cand_cols)):
                    if j in base:
                        continue
                    nxt = tuple(sorted(base + (j,)))
                    if nxt in seen:
                        continue
                    seen.add(nxt)
                    subsets_set.add(nxt)
                    obj = _evaluate_subset(X_tr, y_tr, env_masks, nxt, env_var_penalty, worst_env_penalty, complexity_penalty)[0]
                    next_cands.append((obj, nxt))
            next_cands.sort(key=lambda x: x[0])
            beam = [c for _, c in next_cands[:beam_width]]
        subsets = sorted(subsets_set)

    cand_test = None
    y_te = None
    if test_df is not None and len(test_df) > 0:
        cand_test, _, _ = build_candidate_frame(
            test_df,
            predictors,
            include_interactions=include_interactions,
            include_ratios=include_ratios,
            include_logs=include_logs,
            include_hinges=include_hinges,
            hinge_quantiles=hinge_quantiles,
            ratio_scales=scales,
            hinge_knots=knots,
        )
        y_te = test_df[target].to_numpy(dtype=float)

    evaluated: list[DiscoveredLaw] = []
    for comb in subsets:
        obj, mean_rmse, worst_rmse, disp, intercept, slopes = _evaluate_subset(
            X_tr, y_tr, env_masks, comb, env_var_penalty, worst_env_penalty, complexity_penalty
        )
        terms = [cand_cols[i] for i in comb]
        coef_map = {t: round(float(slopes[k]), 6) for k, t in enumerate(terms)}
        expr = _format_expression(intercept, coef_map)
        hold_rmse = None
        hold_r2 = None
        if cand_test is not None and y_te is not None:
            Xt = cand_test[terms].to_numpy(dtype=float)
            pred = intercept + Xt @ slopes
            if np.all(np.isfinite(pred)):
                rss = float(np.sum((y_te - pred) ** 2))
                tss = float(np.sum((y_te - np.mean(y_te)) ** 2))
                hold_rmse = round(float(np.sqrt(rss / len(y_te))), 5)
                hold_r2 = round(float(1.0 - rss / tss), 5) if tss > 0 else 0.0

        evaluated.append(
            DiscoveredLaw(
                terms=terms,
                expression=expr,
                intercept=round(float(intercept), 6),
                coef=coef_map,
                complexity=len(terms),
                mean_env_rmse=round(mean_rmse, 5),
                worst_env_rmse=round(worst_rmse, 5),
                coef_dispersion=round(disp, 6),
                objective=round(obj, 6),
                holdout_rmse=hold_rmse,
                holdout_r2=hold_r2,
            )
        )

    evaluated.sort(key=lambda x: x.objective)
    best = evaluated[0]
    pareto = _pareto_frontier(evaluated)

    stability: dict[str, float] | None = None
    if n_bootstrap > 0:
        rng = np.random.default_rng(seed)
        counts: dict[str, int] = {t: 0 for t in cand_cols}
        for _ in range(n_bootstrap):
            b_idx = []
            for mask in env_masks:
                pos = np.flatnonzero(mask)
                b_idx.append(rng.choice(pos, size=pos.size, replace=True))
            idx_all = np.concatenate(b_idx)
            Xb = X_tr[idx_all]
            yb = y_tr[idx_all]
            eb = envs_tr[idx_all]
            masks_b = [eb == lbl for lbl in pd.unique(pd.Series(eb)) if int(np.sum(eb == lbl)) >= min_env_obs]
            if not masks_b:
                masks_b = [np.ones(len(yb), dtype=bool)]
            best_obj = float("inf")
            best_comb = subsets[0]
            for comb in subsets:
                obj_b = _evaluate_subset(Xb, yb, masks_b, comb, env_var_penalty, worst_env_penalty, complexity_penalty)[0]
                if obj_b < best_obj:
                    best_obj = obj_b
                    best_comb = comb
            for j in best_comb:
                counts[cand_cols[j]] += 1
        stability = {t: round(counts[t] / n_bootstrap, 4) for t in cand_cols if counts[t] > 0}

    try:
        sym_map = {t: sp.Symbol(f"x{k}") for k, t in enumerate(best.terms)}
        ex = sp.Float(best.intercept)
        for t, c in best.coef.items():
            ex += sp.Float(c) * sym_map[t]
        sympy_expr = str(sp.simplify(ex))
    except Exception:
        sympy_expr = best.expression

    return {
        "target": target,
        "env_col": env_col,
        "candidates": cand_cols,
        "best": best,
        "pareto": pareto,
        "top": evaluated[:10],
        "sympy_template": sympy_expr,
        "unit_check": check_unit_tags(best.terms, units) if units else None,
        "selection_freq": stability,
    }


def discover_sindy_dynamics(
    df: pd.DataFrame,
    state_cols: list[str],
    env_col: str,
    time_col: str,
    entity_col: str | None = None,
    max_terms: int = 3,
    include_interactions: bool = False,
) -> dict[str, Any]:
    """SINDy-style invariant sparse difference-equation discovery: Δx_{i,t} = f(x_{t-1})."""
    cols = list(dict.fromkeys([time_col, env_col] + list(state_cols) + ([entity_col] if entity_col else [])))
    sort_cols = [entity_col, time_col] if entity_col else [time_col]
    work = df[cols].dropna().sort_values(sort_cols).copy()
    grp = work.groupby(entity_col, sort=False) if entity_col else None
    lag_names: list[str] = []
    for s in state_cols:
        lag_c = f"lag_{s}"
        work[lag_c] = grp[s].shift(1) if grp is not None else work[s].shift(1)
        work[f"d_{s}"] = work[s] - work[lag_c]
        lag_names.append(lag_c)
    work = work.dropna().reset_index(drop=True)

    equations: list[dict[str, Any]] = []
    for s in state_cols:
        d_col = f"d_{s}"
        res = discover_laws(
            work,
            target=d_col,
            predictors=lag_names,
            env_col=env_col,
            max_terms=max_terms,
            include_interactions=include_interactions,
        )
        best = res["best"]
        equations.append({
            "state": s,
            "lhs": f"d_{s}",
            "expression": best.expression,
            "terms": best.terms,
            "mean_env_rmse": best.mean_env_rmse,
            "worst_env_rmse": best.worst_env_rmse,
            "coef_dispersion": best.coef_dispersion,
        })
    return {"states": list(state_cols), "env_col": env_col, "n_obs": int(len(work)), "equations": equations}
