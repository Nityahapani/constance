from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from constance.autolaw import discover_laws
from constance.conformal import split_conformal_interval
from constance.data import (
    DATA_DIR,
    load_bis_credit_gap,
    load_bis_eer_panel,
    load_bis_long_cpi,
    load_bis_policy_rates,
    load_india_monthly,
    load_india_states,
    load_owid_co2,
    load_us_counties,
    load_world_panel,
)
from constance.invariant_ml import fit_group_dro_linear, fit_irm_linear
from constance.invariance import audit_law, icp, nonlinear_icp, select_anchor_gamma
from constance.ols import _solve_ls, fit_ols
from constance.quantile import quantile_invariance_profile
from constance.regimes import bai_perron_breaks, local_projections, state_dependent_lp
from constance.robustness import benjamini_hochberg, holm_bonferroni, spec_curve
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingRegressor


@dataclass
class SyntheticWorld:
    name: str
    description: str
    df: pd.DataFrame
    target: str
    predictors: list[str]
    env_col: str
    time_col: str | None
    true_parents: list[str] | None
    true_verdict: str
    holdout_envs: list[str]
    expected_signs: dict[str, int]
    allow_intercept_shift: bool = False


def make_synthetic_worlds(seed: int = 42, n_per_env: int = 120) -> list[SyntheticWorld]:
    rng = np.random.default_rng(seed)
    worlds: list[SyntheticWorld] = []

    # 1. New Keynesian Phillips curve with Taylor-rule regime switches.
    rows = []
    # (env_name, policy_phi_pi, demand_mean, demand_sd, supply_sd, is_holdout)
    regimes = [
        ("passive_70s", 0.7, 1.5, 1.4, 0.8),
        ("disinflation_80s", 2.1, -0.8, 1.6, 0.6),
        ("great_mod", 1.5, 0.1, 0.8, 0.4),
        ("low_rate_10s", 1.1, -0.4, 1.0, 0.5),
        ("supply_shock_20s", 1.8, 0.7, 1.3, 1.4),
    ]
    for r_idx, (env, phi, d_mu, d_sd, s_sd) in enumerate(regimes):
        pi_prev = 2.0
        for t in range(n_per_env):
            supply = rng.normal(0.0, s_sd)
            d_shock = rng.normal(d_mu, d_sd)
            gap = (d_shock - 0.5 * phi * pi_prev) / (1.0 + 0.15 * phi) + rng.normal(0.0, 0.4)
            pi = 0.65 * pi_prev + 0.35 * gap + supply + rng.normal(0.0, 0.25)
            # Observed policy rate reacts differently in every regime (spurious downstream child)
            rate = phi * pi + 0.4 * gap + rng.normal(0.0, 0.3)
            rows.append({
                "env": env,
                "t": r_idx * n_per_env + t,
                "inflation": pi,
                "lag_inflation": pi_prev,
                "output_gap": gap,
                "policy_rate": rate,
                "supply_cost": supply,
            })
            pi_prev = pi
    worlds.append(
        SyntheticWorld(
            name="nk_phillips_taylor",
            description="Phillips curve under shifting Taylor-rule policy weights; policy_rate is endogenous.",
            df=pd.DataFrame(rows),
            target="inflation",
            predictors=["lag_inflation", "output_gap", "supply_cost", "policy_rate"],
            env_col="env",
            time_col="t",
            true_parents=["lag_inflation", "output_gap", "supply_cost"],
            true_verdict="conditional",
            holdout_envs=["supply_shock_20s"],
            expected_signs={"lag_inflation": 1, "output_gap": 1, "supply_cost": 1},
        )
    )

    # 2. Spurious hidden confounder: z is strongly correlated in-sample but driven by shifting confounder u.
    rows = []
    for env, u_shift, x_shift in [
        ("env_a", 0.0, 0.0),
        ("env_b", 2.5, -1.5),
        ("env_c", -2.0, 2.0),
        ("env_d", 4.0, 0.5),
    ]:
        for t in range(n_per_env):
            u = rng.normal(u_shift, 1.0)
            x_true = rng.normal(x_shift, 1.2)
            y = 1.2 * x_true + 0.9 * u + rng.normal(0.0, 0.3)
            # z_child follows y + env-dependent drift, creating spurious pooled correlation
            z_child = 0.8 * y + (1.0 if env in ("env_a", "env_b") else -0.8) * u + rng.normal(0.0, 0.25)
            rows.append({"env": env, "t": t, "y": y, "x_true": x_true, "z_spurious": z_child})
    worlds.append(
        SyntheticWorld(
            name="spurious_confounded",
            description="Unobserved confounder shifts across environments; z_spurious is a shifting child of y.",
            df=pd.DataFrame(rows),
            target="y",
            predictors=["x_true", "z_spurious"],
            env_col="env",
            time_col=None,
            true_parents=["x_true"],
            true_verdict="spurious",
            holdout_envs=["env_d"],
            expected_signs={"x_true": 1},
        )
    )

    # 3. True mechanism break (negative control): slope changes sign across regimes.
    rows = []
    for env, slope in [("regime_1", 1.1), ("regime_2", 0.9), ("regime_3", -0.8), ("regime_4", -1.0)]:
        for t in range(n_per_env):
            x = rng.normal(0.0, 1.5)
            y = slope * x + rng.normal(0.0, 0.4)
            rows.append({"env": env, "t": t + len(rows), "y": y, "x": x})
    worlds.append(
        SyntheticWorld(
            name="mechanism_break",
            description="True structural slope flips sign between regimes.",
            df=pd.DataFrame(rows),
            target="y",
            predictors=["x"],
            env_col="env",
            time_col="t",
            true_parents=None,
            true_verdict="spurious",
            holdout_envs=["regime_4"],
            expected_signs={},
        )
    )

    # 4. Invariant Euler-style consumption growth law across income tiers.
    rows = []
    for env, mu_r, sd_r, mu_y in [
        ("low_inc", 4.0, 2.0, 5.5),
        ("mid_inc", 2.5, 1.5, 3.8),
        ("high_inc", 0.8, 1.0, 2.0),
        ("em_shift", 5.5, 2.5, 6.2),
    ]:
        for t in range(n_per_env):
            r = rng.normal(mu_r, sd_r)
            dy = rng.normal(mu_y, 1.2)
            dc = 0.55 * r + 0.40 * dy + rng.normal(0.0, 0.35)
            noise_ind = rng.normal(0.0, 2.0)
            rows.append({"env": env, "t": t, "dc": dc, "real_rate": r, "income_growth": dy, "noise_ind": noise_ind})
    worlds.append(
        SyntheticWorld(
            name="euler_consumption",
            description="Stable consumption growth equation across distinct macro volatility tiers.",
            df=pd.DataFrame(rows),
            target="dc",
            predictors=["real_rate", "income_growth", "noise_ind"],
            env_col="env",
            time_col=None,
            true_parents=["real_rate", "income_growth"],
            true_verdict="invariant",
            holdout_envs=["em_shift"],
            expected_signs={"real_rate": 1, "income_growth": 1},
        )
    )

    # 5. Base-year rebase jump: same real elasticity, level shift mimics CPI/GDP rebase.
    rows = []
    for env, x_sd, level_jump in [("base_2012", 1.0, 0.0), ("base_2022", 2.4, 3.5), ("base_2024", 1.6, -2.0)]:
        for t in range(n_per_env):
            x = rng.normal(0.0, x_sd)
            y = level_jump + 0.75 * x + rng.normal(0.0, 0.3)
            rows.append({"env": env, "t": t, "y": y, "x": x})
    worlds.append(
        SyntheticWorld(
            name="rebase_jump",
            description="Base-year definition jump shifts intercepts while leaving the slope unchanged.",
            df=pd.DataFrame(rows),
            target="y",
            predictors=["x"],
            env_col="env",
            time_col=None,
            true_parents=["x"],
            true_verdict="invariant",
            holdout_envs=["base_2024"],
            expected_signs={"x": 1},
            allow_intercept_shift=True,
        )
    )

    # 6. Unidentifiable control: identical distributions across environments (no shift to separate x1, x2).
    rows = []
    for env in ["e1", "e2", "e3"]:
        for t in range(n_per_env):
            x1 = rng.normal(0.0, 1.0)
            x2 = 0.99 * x1 + rng.normal(0.0, 0.14)
            y = 0.5 * x1 + 0.5 * x2 + rng.normal(0.0, 0.4)
            rows.append({"env": env, "t": t, "y": y, "x1": x1, "x2": x2})
    worlds.append(
        SyntheticWorld(
            name="unidentifiable_control",
            description="No interventional shift and collinear predictors; ICP should abstain.",
            df=pd.DataFrame(rows),
            target="y",
            predictors=["x1", "x2"],
            env_col="env",
            time_col=None,
            true_parents=["x1", "x2"],
            true_verdict="unidentified",
            holdout_envs=["e3"],
            expected_signs={},
        )
    )

    # 7. Nonlinear threshold response: linear ICP rejects, nonlinear ICP identifies x.
    rows = []
    for env, mu_x in [("nl_lo", -1.5), ("nl_mid", 0.0), ("nl_hi", 1.8), ("nl_ext", 2.5)]:
        x = rng.normal(mu_x, 1.0, size=n_per_env)
        z = rng.normal(0.0, 1.0, size=n_per_env)
        y = 0.2 * x + 1.8 * np.maximum(0.0, x) + rng.normal(0.0, 0.3, size=n_per_env)
        for xi, zi, yi in zip(x, z, y):
            rows.append({"env": env, "x": xi, "z_noise": zi, "y": yi})
    worlds.append(
        SyntheticWorld(
            name="nonlinear_threshold",
            description="Piecewise threshold slope; linear tests reject while nonlinear ICP recovers x.",
            df=pd.DataFrame(rows),
            target="y",
            predictors=["x", "z_noise"],
            env_col="env",
            time_col=None,
            true_parents=["x"],
            true_verdict="fragile",
            holdout_envs=["nl_ext"],
            expected_signs={"x": 1},
        )
    )

    # 8. Weak-instrument trap: tiny shift with strong confounding; audit abstains rather than trusting weak IV.
    rows = []
    for env, shift in [("w0", -0.05), ("w1", 0.0), ("w2", 0.05), ("w3", 0.1)]:
        u = rng.normal(0.0, 1.2, size=n_per_env)
        x = shift + 0.9 * u + rng.normal(0.0, 0.4, size=n_per_env)
        y = 0.8 * x + 1.1 * u + rng.normal(0.0, 0.3, size=n_per_env)
        for xi, yi in zip(x, y):
            rows.append({"env": env, "x": xi, "y": yi})
    worlds.append(
        SyntheticWorld(
            name="weak_instrument_trap",
            description="Tiny cross-env shift under confounding; aggressive IV amplifies noise.",
            df=pd.DataFrame(rows),
            target="y",
            predictors=["x"],
            env_col="env",
            time_col=None,
            true_parents=["x"],
            true_verdict="unidentified",
            holdout_envs=["w3"],
            expected_signs={"x": 1},
        )
    )

    # 9. Debt-growth cliff: growth declines steeply once debt crosses 90.
    rows = []
    for env, mu_d in [("low_debt", 45.0), ("mid_debt", 75.0), ("high_debt", 110.0), ("stress_debt", 130.0)]:
        d = np.clip(rng.normal(mu_d, 18.0, size=n_per_env), 5.0, 200.0)
        z = rng.normal(0.0, 1.0, size=n_per_env)
        g = 3.5 - 0.01 * d - 0.05 * np.maximum(0.0, d - 90.0) + rng.normal(0.0, 0.45, size=n_per_env)
        for di, zi, gi in zip(d, z, g):
            rows.append({"env": env, "debt": di, "noise_macro": zi, "growth": gi})
    worlds.append(
        SyntheticWorld(
            name="debt_growth_cliff",
            description="Growth slows sharply above debt=90 threshold.",
            df=pd.DataFrame(rows),
            target="growth",
            predictors=["debt", "noise_macro"],
            env_col="env",
            time_col=None,
            true_parents=["debt"],
            true_verdict="fragile",
            holdout_envs=["stress_debt"],
            expected_signs={"debt": -1},
        )
    )

    # 10. Reverse feedback: observed proxy reacts to target with regime-specific coefficient.
    rows = []
    for env, fb, mu_ex in [("fb_pos", 1.2, -1.5), ("fb_flat", 0.1, 0.0), ("fb_neg", -0.9, 1.5), ("fb_rev", -1.4, 2.5)]:
        exog = rng.normal(mu_ex, 1.5, size=n_per_env)
        y = 0.9 * exog + rng.normal(0.0, 0.4, size=n_per_env)
        proxy = fb * y + rng.normal(0.0, 0.5, size=n_per_env)
        for xi, pi, yi in zip(exog, proxy, y):
            rows.append({"env": env, "exog": xi, "feedback_proxy": pi, "y": yi})
    worlds.append(
        SyntheticWorld(
            name="policy_feedback_reverse",
            description="Simultaneous feedback shifts proxy correlation across regimes.",
            df=pd.DataFrame(rows),
            target="y",
            predictors=["exog", "feedback_proxy"],
            env_col="env",
            time_col=None,
            true_parents=["exog"],
            true_verdict="conditional",
            holdout_envs=["fb_rev"],
            expected_signs={"exog": 1},
        )
    )

    # 11. IRM variance-shift world: spurious feature flips sign/noise across envs.
    rows = []
    for env, sig_s, flip_s in [("v0", 0.25, 1.0), ("v1", 0.6, 1.0), ("v2", 1.5, 0.3), ("v_ood", 0.25, -1.0)]:
        xc = rng.normal(0.0, 1.2, size=n_per_env)
        y = 1.4 * xc + rng.normal(0.0, 0.4, size=n_per_env)
        xs = flip_s * y + rng.normal(0.0, sig_s, size=n_per_env)
        for a, b, yi in zip(xc, xs, y):
            rows.append({"env": env, "causal_x": a, "spurious_s": b, "y": yi})
    worlds.append(
        SyntheticWorld(
            name="irm_variance_shift",
            description="Spurious child flips sign out-of-distribution; tests IRM/GroupDRO/ICP robustness.",
            df=pd.DataFrame(rows),
            target="y",
            predictors=["causal_x", "spurious_s"],
            env_col="env",
            time_col=None,
            true_parents=["causal_x"],
            true_verdict="unidentified",
            holdout_envs=["v_ood"],
            expected_signs={"causal_x": 1},
        )
    )

    # 12. Tail quantile shift: conditional median stays ~1.0 while upper-tail dispersion explodes.
    rows = []
    for env, scale in [("q_calm", 0.15), ("q_mild", 0.35), ("q_stress", 1.8), ("q_ext", 2.2)]:
        x = rng.uniform(0.5, 3.0, size=n_per_env)
        eps = rng.exponential(1.0, size=n_per_env) - np.log(2.0)
        y = 1.0 * x + scale * x * eps
        for xi, yi in zip(x, y):
            rows.append({"env": env, "x": xi, "y": yi})
    worlds.append(
        SyntheticWorld(
            name="tail_quantile_shift",
            description="Stable median slope with heteroskedastic upper-tail shift across regimes.",
            df=pd.DataFrame(rows),
            target="y",
            predictors=["x"],
            env_col="env",
            time_col=None,
            true_parents=["x"],
            true_verdict="fragile",
            holdout_envs=["q_ext"],
            expected_signs={"x": 1},
        )
    )

    return worlds


def _predict_linear(intercept: float, coef: np.ndarray, X: np.ndarray) -> np.ndarray:
    return intercept + X @ coef


def _rmse(y: np.ndarray, pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y - pred) ** 2)))


def _r2(y: np.ndarray, pred: np.ndarray) -> float:
    rss = float(np.sum((y - pred) ** 2))
    tss = float(np.sum((y - np.mean(y)) ** 2))
    return float(1.0 - rss / tss) if tss > 0 else 0.0


def evaluate_models_on_panel(
    df: pd.DataFrame,
    target: str,
    predictors: list[str],
    env_col: str,
    holdout_envs: list[Any],
    true_parents: list[str] | None = None,
) -> list[dict[str, Any]]:
    sub = df[[target, env_col] + predictors].dropna().copy()
    hold_set = set(holdout_envs)
    tr = sub[~sub[env_col].isin(hold_set)]
    te = sub[sub[env_col].isin(hold_set)]
    if len(tr) < 10 or len(te) < 3:
        raise ValueError("Train/holdout split too small")

    X_tr = tr[predictors].to_numpy(dtype=float)
    y_tr = tr[target].to_numpy(dtype=float)
    e_tr = tr[env_col].to_numpy()
    X_te = te[predictors].to_numpy(dtype=float)
    y_te = te[target].to_numpy(dtype=float)

    results: list[dict[str, Any]] = []

    def add_row(model: str, pred: np.ndarray, selected: list[str]) -> None:
        f1 = None
        if true_parents is not None:
            tp = len(set(selected) & set(true_parents))
            denom = len(selected) + len(true_parents)
            f1 = round(2.0 * tp / denom, 4) if denom > 0 else 1.0
        results.append({
            "model": model,
            "holdout_rmse": round(_rmse(y_te, pred), 5),
            "holdout_r2": round(_r2(y_te, pred), 5),
            "selected": selected,
            "parent_f1": f1,
        })

    ols = fit_ols(X_tr, y_tr, names=predictors)
    add_row("pooled_ols", _predict_linear(ols.coef[0], np.array(ols.coef[1:]), X_te), list(predictors))

    # Fixed effects (within estimator; uses training global mean as intercept for OOD)
    X_dm = X_tr.copy()
    y_dm = y_tr.copy()
    for lbl in pd.unique(pd.Series(e_tr)):
        m = e_tr == lbl
        X_dm[m] -= np.mean(X_dm[m], axis=0)
        y_dm[m] -= np.mean(y_dm[m])
    b_fe, _ = _solve_ls(X_dm, y_dm)
    i_fe = float(np.mean(y_tr) - np.mean(X_tr, axis=0) @ b_fe)
    add_row("fixed_effects", _predict_linear(i_fe, b_fe, X_te), list(predictors))

    ridge = Ridge(alpha=1.0).fit(X_tr, y_tr)
    add_row("ridge", ridge.predict(X_te), list(predictors))

    ar_cv = select_anchor_gamma(X_tr, y_tr, e_tr, names=predictors)["fit"]
    add_row("anchor_cv", _predict_linear(ar_cv.intercept, np.array(ar_cv.coef), X_te), list(predictors))

    irm = fit_irm_linear(X_tr, y_tr, e_tr, penalty_weight=10.0)
    add_row("irm_linear", _predict_linear(irm["intercept"], irm["coef"], X_te), list(predictors))

    dro = fit_group_dro_linear(X_tr, y_tr, e_tr, l2=1e-2)
    add_row("group_dro", _predict_linear(dro["intercept"], dro["coef"], X_te), list(predictors))

    gbm = HistGradientBoostingRegressor(max_depth=3, max_iter=80, learning_rate=0.08, random_state=42)
    gbm.fit(X_tr, y_tr)
    add_row("hist_gbm", gbm.predict(X_te), list(predictors))

    icp_res = icp(X_tr, y_tr, e_tr, names=predictors, alpha=0.05)
    sel_icp = icp_res.estimate if (icp_res.estimate and len(icp_res.estimate) > 0) else []
    if sel_icp:
        idx = [predictors.index(p) for p in sel_icp]
        fit_i = fit_ols(X_tr[:, idx], y_tr, names=sel_icp)
        pred_i = _predict_linear(fit_i.coef[0], np.array(fit_i.coef[1:]), X_te[:, idx])
        add_row("icp_ols", pred_i, sel_icp)
    else:
        pred_i = np.full_like(y_te, float(np.mean(y_tr)))
        add_row("icp_ols", pred_i, [])

    auto = discover_laws(
        tr,
        target=target,
        predictors=predictors,
        env_col=env_col,
        max_terms=min(3, len(predictors)),
        include_interactions=False,
        include_ratios=False,
        include_logs=False,
    )
    best = auto["best"]
    b_vec = np.array([best.coef[t] for t in best.terms], dtype=float)
    idx_a = [predictors.index(t) for t in best.terms]
    add_row("autolaw", _predict_linear(best.intercept, b_vec, X_te[:, idx_a]), list(best.terms))

    return results


def run_synthetic_benchmark(seed: int = 42, n_per_env: int = 120) -> dict[str, Any]:
    worlds = make_synthetic_worlds(seed=seed, n_per_env=n_per_env)
    per_world = []
    agg: dict[str, list[dict[str, Any]]] = {}

    for w in worlds:
        audit = audit_law(
            w.df,
            target=w.target,
            predictors=w.predictors,
            env_col=w.env_col,
            name=w.name,
            time_col=w.time_col,
            expected_signs=w.expected_signs,
            icp_demean=w.allow_intercept_shift,
        )
        rows = evaluate_models_on_panel(
            w.df,
            target=w.target,
            predictors=w.predictors,
            env_col=w.env_col,
            holdout_envs=w.holdout_envs,
            true_parents=w.true_parents,
        )
        for r in rows:
            agg.setdefault(r["model"], []).append(r)

        icp_nl = None
        if w.name == "nonlinear_threshold":
            icp_nl = nonlinear_icp(
                w.df[w.predictors].to_numpy(dtype=float),
                w.df[w.target].to_numpy(dtype=float),
                w.df[w.env_col].to_numpy(),
                names=w.predictors,
                degree=4,
            )
        per_world.append({
            "world": w.name,
            "description": w.description,
            "true_verdict": w.true_verdict,
            "audit_verdict": audit.verdict,
            "autonomy_score": audit.autonomy_score,
            "icp_status": audit.icp.status if audit.icp else None,
            "icp_estimate": audit.icp.estimate if audit.icp else None,
            "nonlinear_icp_estimate": icp_nl.estimate if icp_nl else None,
            "true_parents": w.true_parents,
            "models": rows,
        })

    summary = []
    for model, items in agg.items():
        rmses = [x["holdout_rmse"] for x in items]
        r2s = [x["holdout_r2"] for x in items]
        f1s = [x["parent_f1"] for x in items if x["parent_f1"] is not None]
        summary.append({
            "model": model,
            "mean_holdout_rmse": round(float(np.mean(rmses)), 5),
            "mean_holdout_r2": round(float(np.mean(r2s)), 5),
            "mean_parent_f1": round(float(np.mean(f1s)), 4) if f1s else None,
        })
    summary.sort(key=lambda x: x["mean_holdout_rmse"])

    return {
        "seed": seed,
        "n_per_env": n_per_env,
        "worlds": per_world,
        "summary": summary,
    }


def _eval_transfer_task(
    name: str,
    description: str,
    df: pd.DataFrame,
    target: str,
    predictors: list[str],
    env_col: str,
    holdout_envs: list[Any],
) -> dict[str, Any]:
    sub = df[list(dict.fromkeys([target, env_col] + predictors))].dropna().copy()
    hold_set = set(holdout_envs)
    tr = sub[~sub[env_col].isin(hold_set)]
    te = sub[sub[env_col].isin(hold_set)]
    X_tr = tr[predictors].to_numpy(dtype=float)
    y_tr = tr[target].to_numpy(dtype=float)
    e_tr = tr[env_col].to_numpy()
    X_te = te[predictors].to_numpy(dtype=float)
    y_te = te[target].to_numpy(dtype=float)

    rows = []

    def record(model: str, pred_tr: np.ndarray, pred_te: np.ndarray) -> None:
        iv = split_conformal_interval(y_tr - pred_tr, pred_te, alpha=0.10)
        cov = float(np.mean((y_te >= iv.lower) & (y_te <= iv.upper)))
        width = float(np.mean(iv.upper - iv.lower))
        rows.append({
            "model": model,
            "ood_rmse": round(_rmse(y_te, pred_te), 5),
            "ood_r2": round(_r2(y_te, pred_te), 5),
            "cov90": round(cov, 4),
            "width90": round(width, 4),
        })

    ols = fit_ols(X_tr, y_tr, names=predictors)
    b_ols = np.array(ols.coef[1:], dtype=float)
    record("pooled_ols", ols.coef[0] + X_tr @ b_ols, ols.coef[0] + X_te @ b_ols)

    X_dm, y_dm = X_tr.copy(), y_tr.copy()
    for lbl in pd.unique(pd.Series(e_tr)):
        m = e_tr == lbl
        X_dm[m] -= np.mean(X_dm[m], axis=0)
        y_dm[m] -= np.mean(y_dm[m])
    b_fe, _ = _solve_ls(X_dm, y_dm)
    i_fe = float(np.mean(y_tr) - np.mean(X_tr, axis=0) @ b_fe)
    record("fixed_effects", i_fe + X_tr @ b_fe, i_fe + X_te @ b_fe)

    ridge = Ridge(alpha=1.0).fit(X_tr, y_tr)
    record("ridge", ridge.predict(X_tr), ridge.predict(X_te))

    ar = select_anchor_gamma(X_tr, y_tr, e_tr, names=predictors)["fit"]
    b_ar = np.array(ar.coef, dtype=float)
    record("anchor_cv", ar.intercept + X_tr @ b_ar, ar.intercept + X_te @ b_ar)

    irm = fit_irm_linear(X_tr, y_tr, e_tr, penalty_weight=10.0)
    record("irm_linear", irm["intercept"] + X_tr @ irm["coef"], irm["intercept"] + X_te @ irm["coef"])

    dro = fit_group_dro_linear(X_tr, y_tr, e_tr, l2=1e-2)
    record("group_dro", dro["intercept"] + X_tr @ dro["coef"], dro["intercept"] + X_te @ dro["coef"])

    gbm = HistGradientBoostingRegressor(max_depth=3, max_iter=80, learning_rate=0.08, random_state=42)
    gbm.fit(X_tr, y_tr)
    record("hist_gbm", gbm.predict(X_tr), gbm.predict(X_te))

    auto = discover_laws(tr, target=target, predictors=predictors, env_col=env_col, max_terms=len(predictors))
    best = auto["best"]
    idx = [predictors.index(t) for t in best.terms]
    b_auto = np.array([best.coef[t] for t in best.terms], dtype=float)
    record("autolaw", best.intercept + X_tr[:, idx] @ b_auto, best.intercept + X_te[:, idx] @ b_auto)

    rows.sort(key=lambda r: r["ood_rmse"])
    return {
        "task": name,
        "description": description,
        "n_train": int(len(tr)),
        "n_test": int(len(te)),
        "holdout_envs": [str(x) for x in holdout_envs],
        "models": rows,
    }


def run_real_transfer_benchmark(data_dir: Path | str | None = None) -> dict[str, Any]:
    dd = Path(data_dir) if data_dir else DATA_DIR
    tasks: list[dict[str, Any]] = []

    wp = load_world_panel(dd / "world_panel.csv")
    wp_okun = wp[wp["gdp_growth"].between(-25, 25) & wp["d_unemployment"].between(-10, 10)]
    tasks.append(_eval_transfer_task(
        "okun_high_to_em",
        "Train High income -> test zero-shot on middle/low income countries.",
        wp_okun,
        target="d_unemployment",
        predictors=["gdp_growth"],
        env_col="income_group",
        holdout_envs=["Upper middle income", "Lower middle income", "Low income"],
    ))

    wp_pc = wp[wp["inflation"].between(-10, 50) & wp["lag_inflation"].between(-10, 50)]
    tasks.append(_eval_transfer_task(
        "phillips_pre2020_to_post",
        "Train 1990-2019 -> test zero-shot on 2020-2025 inflation surge.",
        wp_pc,
        target="inflation",
        predictors=["lag_inflation", "unemployment"],
        env_col="period",
        holdout_envs=["2020-2025"],
    ))

    wp_qtm = wp[wp["inflation"].between(-10, 80) & wp["excess_money_growth"].between(-40, 100)]
    tasks.append(_eval_transfer_task(
        "qtm_high_to_low",
        "Train High/Upper-mid income -> test Lower-mid/Low income.",
        wp_qtm,
        target="inflation",
        predictors=["excess_money_growth"],
        env_col="income_group",
        holdout_envs=["Lower middle income", "Low income"],
    ))

    if (dd / "bis_policy_rates.csv").exists():
        bis = load_bis_policy_rates(dd / "bis_policy_rates.csv")
        bis_f = bis[bis["policy_rate"].between(-2, 40) & bis["inflation"].between(-5, 40) & bis["gdp_growth"].between(-20, 20)]
        tasks.append(_eval_transfer_task(
            "taylor_ae_to_em",
            "Train advanced-economy central banks -> test emerging markets.",
            bis_f,
            target="policy_rate",
            predictors=["lag_policy_rate", "inflation", "gdp_growth"],
            env_col="econ_group",
            holdout_envs=["EM"],
        ))

    if (dd / "india_monthly.csv").exists():
        im = load_india_monthly(dd / "india_monthly.csv")
        tasks.append(_eval_transfer_task(
            "india_repo_pre2020_to_post",
            "Train RBI repo rule 2013-2019 -> test 2020-2025.",
            im,
            target="repo_rate",
            predictors=["lag_repo_rate", "cpi_general_infl", "iip_general_growth"],
            env_col="regime",
            holdout_envs=["post_2020_2025"],
        ))

    if (dd / "us_counties.csv").exists():
        us = load_us_counties(dd / "us_counties.csv")
        us_f = us[us["real_gdp_growth"].between(-25, 25) & us["lag_gdp_growth"].between(-25, 25)]
        tasks.append(_eval_transfer_task(
            "us_counties_pre2020_to_post",
            "Train US county growth 2012-2019 -> test 2020-2025.",
            us_f,
            target="real_gdp_growth",
            predictors=["lag_log_real_gdp", "lag_gdp_growth"],
            env_col="period",
            holdout_envs=["2020-2025"],
        ))

    if (dd / "bis_eer_panel.csv").exists():
        ee = load_bis_eer_panel(dd / "bis_eer_panel.csv")
        ee_f = ee[ee["fx_dep_yoy"].between(-40, 60) & ee["cpi_yoy"].between(-5, 40) & ee["lag_cpi_yoy"].between(-5, 40)]
        tasks.append(_eval_transfer_task(
            "erpt_ae_to_em",
            "Train exchange-rate passthrough on AE -> test EM.",
            ee_f,
            target="cpi_yoy",
            predictors=["fx_dep_yoy", "lag_cpi_yoy"],
            env_col="econ_group",
            holdout_envs=["EM"],
        ))

    if (dd / "bis_long_cpi.csv").exists():
        lc = load_bis_long_cpi(dd / "bis_long_cpi.csv")
        lc_f = lc[lc["cpi_yoy"].between(-5, 50) & lc["lag_cpi_yoy"].between(-5, 50)]
        tasks.append(_eval_transfer_task(
            "long_cpi_pre2000_to_post",
            "Train 1970-1999 monthly CPI persistence -> test 2000-2025.",
            lc_f,
            target="cpi_yoy",
            predictors=["lag_cpi_yoy"],
            env_col="era",
            holdout_envs=["2000_2007", "2008_2019", "2020_2025"],
        ))

    if (dd / "owid_co2_panel.csv").exists():
        co = load_owid_co2(dd / "owid_co2_panel.csv")
        co_f = co[co["log_co2_pc"].between(-6, 5)]
        tasks.append(_eval_transfer_task(
            "ekc_pre2005_to_post",
            "Train Environmental Kuznets Curve 1960-2004 -> test 2005-2025.",
            co_f,
            target="log_co2_pc",
            predictors=["log_gdp_pc", "log_gdp_pc_sq"],
            env_col="period",
            holdout_envs=["2005-2015", "2016-2025"],
        ))

    if (dd / "bis_credit_gap.csv").exists():
        cg = load_bis_credit_gap(dd / "bis_credit_gap.csv")
        cg_f = cg[(cg["quarter"] == 4) & cg["credit_gap"].between(-40, 60) & cg["fwd_gdp_growth"].between(-15, 15)]
        tasks.append(_eval_transfer_task(
            "credit_ae_to_em",
            "Train BIS credit-gap growth drag on AE -> test EM.",
            cg_f,
            target="fwd_gdp_growth",
            predictors=["credit_gap"],
            env_col="econ_group",
            holdout_envs=["EM"],
        ))

    agg: dict[str, list[dict[str, Any]]] = {}
    for t in tasks:
        for m in t["models"]:
            agg.setdefault(m["model"], []).append(m)

    summary = []
    for model, items in agg.items():
        summary.append({
            "model": model,
            "mean_ood_rmse": round(float(np.mean([x["ood_rmse"] for x in items])), 5),
            "mean_ood_r2": round(float(np.mean([x["ood_r2"] for x in items])), 5),
            "mean_cov90": round(float(np.mean([x["cov90"] for x in items])), 4),
            "tasks": len(items),
        })
    summary.sort(key=lambda r: r["mean_ood_rmse"])

    return {"tasks": tasks, "summary": summary}


def run_real_discovery_suite(data_dir: Path | str | None = None) -> list[dict[str, Any]]:
    dd = Path(data_dir) if data_dir else DATA_DIR
    out: list[dict[str, Any]] = []

    wp = load_world_panel(dd / "world_panel.csv")
    wp_inf = wp[wp["inflation"].between(-10, 50) & wp["lag_inflation"].between(-10, 50) & wp["excess_money_growth"].between(-40, 100)]
    r1 = discover_laws(
        wp_inf,
        target="inflation",
        predictors=["lag_inflation", "excess_money_growth", "gdp_growth", "unemployment"],
        env_col="period",
        holdout_envs=["2020-2025"],
        max_terms=3,
        include_hinges=True,
    )
    out.append({"name": "global_inflation", "holdout": "2020-2025", "best": r1["best"].to_dict(), "pareto": [p.to_dict() for p in r1["pareto"]]})

    wp_debt = wp[wp["lag_govt_debt_gdp"].between(0, 250) & wp["gdp_growth"].between(-20, 20) & wp["inflation"].between(-10, 40)]
    r2 = discover_laws(
        wp_debt,
        target="gdp_growth",
        predictors=["lag_govt_debt_gdp", "inflation", "investment_gdp"],
        env_col="income_group",
        holdout_envs=["Low income"],
        max_terms=3,
        include_hinges=True,
    )
    out.append({"name": "global_debt_growth", "holdout": "Low income", "best": r2["best"].to_dict(), "pareto": [p.to_dict() for p in r2["pareto"]]})

    if (dd / "india_monthly.csv").exists():
        im = load_india_monthly(dd / "india_monthly.csv")
        r3 = discover_laws(
            im,
            target="cpi_general_infl",
            predictors=["cpi_food_infl", "cpi_misc_infl", "cpi_fuel_infl", "iip_general_growth"],
            env_col="regime",
            holdout_envs=["post_2020_2025"],
            max_terms=3,
            include_hinges=False,
        )
        out.append({"name": "india_headline_cpi", "holdout": "post_2020_2025", "best": r3["best"].to_dict(), "pareto": [p.to_dict() for p in r3["pareto"]]})

    if (dd / "india_states.csv").exists():
        ins = load_india_states(dd / "india_states.csv")
        r4 = discover_laws(
            ins,
            target="gsdp_growth",
            predictors=["lag_gsdp_growth", "lag_log_gsdp", "monsoon_rain_anom_pct", "temp_anom_c"],
            env_col="zone",
            holdout_envs=["South"],
            max_terms=3,
            include_hinges=True,
        )
        out.append({"name": "india_state_gsdp", "holdout": "South", "best": r4["best"].to_dict(), "pareto": [p.to_dict() for p in r4["pareto"]]})

    return out


def run_real_diagnostics_suite(
    data_dir: Path | str | None = None,
    audits: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    dd = Path(data_dir) if data_dir else DATA_DIR
    irfs: list[dict[str, Any]] = []
    breaks: list[dict[str, Any]] = []
    quantiles: list[dict[str, Any]] = []
    spec_curves: list[dict[str, Any]] = []

    wp = load_world_panel(dd / "world_panel.csv")
    wp_inf = wp[wp["inflation"].between(-10, 50) & wp["excess_money_growth"].between(-40, 100)]
    irfs.append({
        "name": "global_money_to_inflation",
        "title": "Global inflation response to +1pp excess money growth (years)",
        "unit": "years",
        "points": local_projections(
            wp_inf, outcome="inflation", shock_col="excess_money_growth",
            time_col="year", controls=["lag_inflation", "gdp_growth"], max_horizon=6, entity_col="iso3",
        ),
    })

    if (dd / "india_monthly.csv").exists():
        im = load_india_monthly(dd / "india_monthly.csv")
        irfs.append({
            "name": "india_repo_to_cpi",
            "title": "India headline CPI response to +1pp RBI repo change (months)",
            "unit": "months",
            "points": local_projections(
                im, outcome="cpi_general_infl", shock_col="d_repo_rate",
                time_col="time_index", controls=["lag_cpi_general_infl", "iip_general_growth"], max_horizon=12,
            ),
        })
        irfs.append({
            "name": "india_food_to_headline",
            "title": "India headline CPI response to +1pp food inflation (months)",
            "unit": "months",
            "points": local_projections(
                im, outcome="cpi_general_infl", shock_col="cpi_food_infl",
                time_col="time_index", controls=["cpi_misc_infl", "cpi_fuel_infl"], max_horizon=10, cumulative=False,
            ),
        })
        breaks.append({
            "name": "india_taylor_rule",
            "title": "India RBI repo rule (monthly, 2013-2025)",
            **bai_perron_breaks(im, target="repo_rate", predictors=["lag_repo_rate", "cpi_general_infl", "iip_general_growth"], time_col="time_index", max_breaks=3),
        })
        quantiles.append({
            "name": "india_food_passthrough",
            "title": "India food -> headline CPI across quantiles & regimes",
            **quantile_invariance_profile(im, target="cpi_general_infl", predictors=["cpi_food_infl", "cpi_misc_infl"], env_col="regime", min_env_obs=25, n_boot=25),
        })
        spec_curves.append({
            "name": "india_taylor_rule",
            **spec_curve(im, target="repo_rate", focus="cpi_general_infl", env_col="regime", controls=["lag_repo_rate", "iip_general_growth"], time_col="time_index"),
        })

    if (dd / "bis_eer_panel.csv").exists():
        ee = load_bis_eer_panel(dd / "bis_eer_panel.csv")
        ee_f = ee[ee["fx_dep_yoy"].between(-40, 60) & ee["cpi_yoy"].between(-5, 40) & ee["lag_cpi_yoy"].between(-5, 40)].copy()
        ee_f["is_em"] = (ee_f["econ_group"] == "EM").astype(float)
        irfs.append({
            "name": "erpt_fx_to_cpi_ae_vs_em",
            "title": "CPI response to +1pp NEER depreciation: AE vs EM (months)",
            "unit": "months",
            "state_dependent": True,
            "state0_label": "AE",
            "state1_label": "EM",
            "points": state_dependent_lp(
                ee_f, outcome="cpi_yoy", shock_col="fx_dep_yoy", state_col="is_em",
                time_col="time_index", controls=["lag_cpi_yoy"], max_horizon=12, entity_col="bis_area",
            ),
        })

    if (dd / "bis_long_cpi.csv").exists():
        lc = load_bis_long_cpi(dd / "bis_long_cpi.csv")
        for area, label in [("US", "US CPI persistence (1970-2025)"), ("IN", "India CPI persistence (1970-2025)")]:
            sub = lc[(lc["bis_area"] == area) & lc["cpi_yoy"].between(-5, 40) & lc["lag_cpi_yoy"].between(-5, 40)]
            if len(sub) >= 120:
                breaks.append({
                    "name": f"{area.lower()}_long_cpi",
                    "title": label,
                    **bai_perron_breaks(sub, target="cpi_yoy", predictors=["lag_cpi_yoy"], time_col="time_index", max_breaks=3),
                })

    if (dd / "bis_policy_rates.csv").exists():
        bis = load_bis_policy_rates(dd / "bis_policy_rates.csv")
        bis_f = bis[bis["policy_rate"].between(-2, 40) & bis["inflation"].between(-5, 40) & bis["gdp_growth"].between(-20, 20)]
        breaks.append({
            "name": "bis_taylor_rule",
            "title": "Global Taylor rule (41 central banks, annual)",
            **bai_perron_breaks(bis_f, target="policy_rate", predictors=["lag_policy_rate", "inflation", "gdp_growth"], time_col="year", max_breaks=3),
        })

    # Quantile tail profiles on core world/credit/co2 laws
    wp_okun = wp[wp["gdp_growth"].between(-25, 25) & wp["d_unemployment"].between(-10, 10)]
    quantiles.append({
        "name": "okun_law",
        "title": "Okun law across income groups & quantiles",
        **quantile_invariance_profile(wp_okun, target="d_unemployment", predictors=["gdp_growth"], env_col="income_group", n_boot=25),
    })
    wp_pc = wp[wp["inflation"].between(-10, 50) & wp["lag_inflation"].between(-10, 50)]
    quantiles.append({
        "name": "phillips_curve",
        "title": "Phillips curve across eras & quantiles",
        **quantile_invariance_profile(wp_pc, target="inflation", predictors=["unemployment", "lag_inflation"], env_col="period", n_boot=25),
    })
    if (dd / "bis_credit_gap.csv").exists():
        cg = load_bis_credit_gap(dd / "bis_credit_gap.csv")
        cg_f = cg[(cg["quarter"] == 4) & cg["credit_gap"].between(-40, 60) & cg["fwd_gdp_growth"].between(-15, 15)]
        quantiles.append({
            "name": "credit_gap_ae_em",
            "title": "Credit-gap growth drag across AE/EM & quantiles",
            **quantile_invariance_profile(cg_f, target="fwd_gdp_growth", predictors=["credit_gap"], env_col="econ_group", n_boot=25),
        })

    # Specification curves for flagship disputed relationships
    spec_curves.append({
        "name": "phillips_curve",
        **spec_curve(wp_pc, target="inflation", focus="unemployment", env_col="period", controls=["lag_inflation", "gdp_growth", "excess_money_growth"], time_col="year"),
    })
    spec_curves.append({
        "name": "okun_law",
        **spec_curve(wp_okun, target="d_unemployment", focus="gdp_growth", env_col="income_group", controls=["inflation", "investment_gdp"], time_col="year"),
    })
    wp_debt = wp[wp["lag_govt_debt_gdp"].between(0, 250) & wp["gdp_growth"].between(-20, 20)]
    spec_curves.append({
        "name": "debt_growth",
        **spec_curve(wp_debt, target="gdp_growth", focus="lag_govt_debt_gdp", env_col="income_group", controls=["inflation", "investment_gdp", "pop_growth"], time_col="year"),
    })
    wp_tr = wp[wp["gdp_growth"].between(-20, 20) & wp["trade_gdp"].between(0, 300)]
    spec_curves.append({
        "name": "trade_growth",
        **spec_curve(wp_tr, target="gdp_growth", focus="trade_gdp", env_col="income_group", controls=["investment_gdp", "inflation", "pop_growth"], time_col="year"),
    })

    # Multiple testing across all audited laws
    fdr_table: list[dict[str, Any]] = []
    if audits:
        het_ps = [float(a["heterogeneity_p"]) for a in audits]
        bh = benjamini_hochberg(het_ps)
        hm = holm_bonferroni(het_ps)
        for a, q_bh, p_hm in zip(audits, bh, hm):
            fdr_table.append({
                "name": a["name"],
                "het_p": round(float(a["heterogeneity_p"]), 6),
                "bh_q": q_bh,
                "holm_p": p_hm,
                "reject_fdr_05": bool(q_bh < 0.05),
            })

    return {
        "local_projections": irfs,
        "bai_perron": breaks,
        "quantile_profiles": quantiles,
        "spec_curves": spec_curves,
        "multiple_testing": fdr_table,
    }
