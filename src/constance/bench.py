from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from constance.autolaw import discover_laws
from constance.conformal import adaptive_conformal_intervals, split_conformal_interval
from constance.data import (
    DATA_DIR,
    load_bis_credit_gap,
    load_bis_dsr,
    load_bis_eer_panel,
    load_bis_long_cpi,
    load_bis_policy_rates,
    load_bis_property_prices,
    load_bis_total_credit,
    load_eu_hicp,
    load_india_monthly,
    load_india_rebase_gva,
    load_india_states,
    load_jst_macrohistory,
    load_owid_co2,
    load_rtdsm_vintages,
    load_us_counties,
    load_world_panel,
)
from constance.forecast import conformal_calibration_curve, diebold_mariano_test
from constance.invariant_ml import fit_group_dro_linear, fit_irm_linear
from constance.invariance import audit_law, icp, nonlinear_icp, select_anchor_gamma
from constance.ols import _solve_ls, fit_ols
from constance.panel import fit_cce, fit_ccemg, fit_panel_fe
from constance.quantile import quantile_invariance_profile
from constance.regimes import bai_perron_breaks, local_projections, state_dependent_lp
from constance.revisions import revision_audit, revision_summary
from constance.robustness import benjamini_hochberg, holm_bonferroni, spec_curve
from constance.spatial import collinearity_diagnostics, pesaran_cd_test
from constance.structural import markov_regime_switch_2state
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
        xn = rng.normal(mu_x, 1.0, size=n_per_env)
        zn = rng.normal(0.0, 1.0, size=n_per_env)
        yn = 0.2 * xn + 1.8 * np.maximum(0.0, xn) + rng.normal(0.0, 0.3, size=n_per_env)
        for xi, zi, yi in zip(xn, zn, yn):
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
        un = rng.normal(0.0, 1.2, size=n_per_env)
        xn = shift + 0.9 * un + rng.normal(0.0, 0.4, size=n_per_env)
        yn = 0.8 * xn + 1.1 * un + rng.normal(0.0, 0.3, size=n_per_env)
        for xi, yi in zip(xn, yn):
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
        yn = 0.9 * exog + rng.normal(0.0, 0.4, size=n_per_env)
        proxy = fb * yn + rng.normal(0.0, 0.5, size=n_per_env)
        for xi, pi, yi in zip(exog, proxy, yn):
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
        yn = 1.4 * xc + rng.normal(0.0, 0.4, size=n_per_env)
        xs = flip_s * yn + rng.normal(0.0, sig_s, size=n_per_env)
        for a, b, yi in zip(xc, xs, yn):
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
        xn = rng.uniform(0.5, 3.0, size=n_per_env)
        eps = rng.exponential(1.0, size=n_per_env) - np.log(2.0)
        yn = 1.0 * xn + scale * xn * eps
        for xi, yi in zip(xn, yn):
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

    summary: list[dict[str, Any]] = []
    for model, items in agg.items():
        rmses = [x["holdout_rmse"] for x in items]
        r2s = [x["holdout_r2"] for x in items]
        f1s = [x["parent_f1"] for x in items if x["parent_f1"] is not None]
        summary.append({
            "model": model,
            "mean_holdout_rmse": round(float(np.mean(rmses)), 5),
            "mean_holdout_r2": round(float(np.mean(r2s)), 5),
            "median_holdout_r2": round(float(np.median(r2s)), 5),
            "mean_skill_score": round(float(np.mean(np.clip(r2s, -2.0, 1.0))), 5),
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
    return_raw: bool = False,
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

    rows: list[dict[str, Any]] = []
    raw_preds: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def record(model: str, pred_tr: np.ndarray, pred_te: np.ndarray) -> None:
        res_tr = y_tr - pred_tr
        iv = split_conformal_interval(res_tr, pred_te, alpha=0.10)
        cov = float(np.mean((y_te >= iv.lower) & (y_te <= iv.upper)))
        width = float(np.mean(iv.upper - iv.lower))
        aci = adaptive_conformal_intervals(res_tr, y_te, pred_te, alpha=0.10, gamma=0.05, window=60)
        raw_preds[model] = (res_tr, pred_te)
        rows.append({
            "model": model,
            "ood_rmse": round(_rmse(y_te, pred_te), 5),
            "ood_r2": round(_r2(y_te, pred_te), 5),
            "cov90": round(cov, 4),
            "width90": round(width, 4),
            "aci90": round(float(aci["aci_coverage"]), 4),
            "aci_width90": round(float(aci["aci_mean_width"]), 4),
            "aci_gain_pp": round(float(aci["aci_coverage"] - cov) * 100.0, 2),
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
    out = {
        "task": name,
        "description": description,
        "n_train": int(len(tr)),
        "n_test": int(len(te)),
        "holdout_envs": [str(x) for x in holdout_envs],
        "models": rows,
    }
    if return_raw:
        out["_raw"] = (y_te, raw_preds)
    return out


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
        return_raw=True,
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
        return_raw=True,
    ))

    # High-shift adversarial task 1: extreme inflation tail (up to 120%)
    wp_pc_hi = wp[wp["inflation"].between(-10, 120) & wp["lag_inflation"].between(-10, 120)]
    tasks.append(_eval_transfer_task(
        "phillips_tail_surge",
        "Adversarial shift: train normal inflation (<2020) -> test 2020-2025 including tail surges up to 120%.",
        wp_pc_hi,
        target="inflation",
        predictors=["lag_inflation", "unemployment", "excess_money_growth"],
        env_col="period",
        holdout_envs=["2020-2025"],
        return_raw=True,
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
        return_raw=True,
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
            return_raw=True,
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
            return_raw=True,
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
            return_raw=True,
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
            return_raw=True,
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
            return_raw=True,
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
            return_raw=True,
        ))

    if (dd / "bis_credit_gap.csv").exists():
        cg = load_bis_credit_gap(dd / "bis_credit_gap.csv")
        cg_f = cg[(cg["quarter"] == 4) & cg["credit_gap"].between(-40, 60) & cg["fwd_gdp_growth"].between(-15, 15)].copy()
        tasks.append(_eval_transfer_task(
            "credit_ae_to_em",
            "Train BIS credit-gap growth drag on AE -> test EM.",
            cg_f,
            target="fwd_gdp_growth",
            predictors=["credit_gap"],
            env_col="econ_group",
            holdout_envs=["EM"],
            return_raw=True,
        ))
        # High-shift adversarial task 2: train normal years -> test 2008-2009 GFC + 2020 crash
        cg_f["shock_env"] = np.where(cg_f["year"].isin([2008, 2009, 2019, 2020]), "crisis", "normal")
        tasks.append(_eval_transfer_task(
            "credit_crisis_shock",
            "Adversarial shift: train normal macro years -> test GFC (2008-09) & COVID (2019-20) forward GDP crash.",
            cg_f,
            target="fwd_gdp_growth",
            predictors=["credit_gap", "wb_inflation"],
            env_col="shock_env",
            holdout_envs=["crisis"],
            return_raw=True,
        ))

    if (dd / "bis_dsr.csv").exists():
        dsr = load_bis_dsr(dd / "bis_dsr.csv")
        dsr_f = dsr[(dsr["quarter"] == 4) & dsr["fwd_gdp_growth"].between(-15, 15)]
        tasks.append(_eval_transfer_task(
            "bis_dsr_ae_to_em",
            "Train BIS private debt-service growth drag on AE -> test EM.",
            dsr_f,
            target="fwd_gdp_growth",
            predictors=["dsr_private"],
            env_col="econ_group",
            holdout_envs=["EM"],
            return_raw=True,
        ))

    if (dd / "eu_hicp.csv").exists():
        eu = load_eu_hicp(dd / "eu_hicp.csv")
        tasks.append(_eval_transfer_task(
            "eu_hicp_core_to_cee",
            "Train Eurostat HICP passthrough on EuroCore/Nordic -> test CEE.",
            eu,
            target="hicp_all",
            predictors=["hicp_energy", "hicp_food", "hicp_core"],
            env_col="eu_group",
            holdout_envs=["CEE"],
            return_raw=True,
        ))

    if (dd / "jst_macrohistory.csv").exists():
        jst = load_jst_macrohistory(dd / "jst_macrohistory.csv")
        jp = jst[jst["inflation"].between(-20, 30)].dropna(subset=["inflation", "d_unemp", "lag_inflation"])
        tasks.append(_eval_transfer_task(
            "jst_phillips_gold_to_fiat",
            "Train 150-year JST Phillips curve on gold/interwar/BW/great_mod -> test post_gfc.",
            jp,
            target="inflation",
            predictors=["d_unemp", "lag_inflation"],
            env_col="era",
            holdout_envs=["post_gfc"],
            return_raw=True,
        ))
        jo = jst[jst["gdp_growth"].between(-20, 20)].dropna(subset=["d_unemp", "gdp_growth"])
        tasks.append(_eval_transfer_task(
            "jst_okun_pre_to_post_gfc",
            "Train 150-year JST Okun law pre-2008 -> test post_gfc.",
            jo,
            target="d_unemp",
            predictors=["gdp_growth"],
            env_col="era",
            holdout_envs=["post_gfc"],
            return_raw=True,
        ))

    if (dd / "bis_property_prices.csv").exists():
        spp = load_bis_property_prices(dd / "bis_property_prices.csv")
        sf = spp[(spp["quarter"] == 4) & spp["real_hpp_yoy"].between(-40, 50) & spp["lag_real_hpp_yoy"].between(-40, 50)]
        tasks.append(_eval_transfer_task(
            "bis_hpp_ae_to_em",
            "Train BIS real house price momentum on AE -> test EM.",
            sf,
            target="real_hpp_yoy",
            predictors=["lag_real_hpp_yoy"],
            env_col="econ_group",
            holdout_envs=["EM"],
            return_raw=True,
        ))

    if (dd / "bis_total_credit.csv").exists():
        tc = load_bis_total_credit(dd / "bis_total_credit.csv")
        tf = tc[(tc["quarter"] == 4) & tc["wb_gdp_growth"].between(-15, 15) & tc["d_total_credit_yoy"].between(-40, 50) & tc["wb_inflation"].between(-5, 30)]
        tasks.append(_eval_transfer_task(
            "bis_tc_ae_to_em",
            "Train BIS total credit buildup vs growth on AE -> test EM.",
            tf,
            target="wb_gdp_growth",
            predictors=["d_total_credit_yoy", "wb_inflation"],
            env_col="econ_group",
            holdout_envs=["EM"],
            return_raw=True,
        ))

    # Extract raw errors per task so every task gets equal weight (1/K), avoiding panel-size dominance.
    from scipy import stats as scipy_stats

    raw_by_task: list[tuple[str, np.ndarray, dict[str, tuple[np.ndarray, np.ndarray]]]] = []
    for t in tasks:
        y_te, preds = t.pop("_raw")
        raw_by_task.append((t["task"], y_te, preds))

    models = sorted(raw_by_task[0][2].keys()) if raw_by_task else []
    alphas = (0.05, 0.10, 0.20, 0.30, 0.50)

    # Task-level RMSE vectors for paired Wilcoxon signed-rank tests (equal weight per task)
    task_rmse: dict[str, np.ndarray] = {
        m: np.array(
            [next(x["ood_rmse"] for x in t["models"] if x["model"] == m) for t in tasks],
            dtype=float,
        )
        for m in models
    }

    # Pairwise task-level Wilcoxon signed-rank p-value matrix (1/K weight per task)
    dm_matrix: dict[str, dict[str, float]] = {}
    for ma in models:
        dm_matrix[ma] = {}
        for mb in models:
            if ma == mb:
                dm_matrix[ma][mb] = 1.0
                continue
            d = task_rmse[ma] - task_rmse[mb]
            if np.all(np.abs(d) < 1e-12):
                dm_matrix[ma][mb] = 1.0
            else:
                try:
                    w_res = scipy_stats.wilcoxon(d, zero_method="wilcox")
                    dm_matrix[ma][mb] = round(float(w_res.pvalue), 6)
                except ValueError:
                    dm_matrix[ma][mb] = 1.0

    # Per-task HLN Diebold-Mariano win/tie/loss counts vs pooled_ols (p < 0.05 within each task)
    dm_wtl: dict[str, str] = {}
    for m in models:
        if m == "pooled_ols" or "pooled_ols" not in models:
            dm_wtl[m] = "0/0/0"
            continue
        wins = ties = losses = 0
        for _, y_te, preds in raw_by_task:
            res_dm = diebold_mariano_test(y_te, preds[m][1], preds["pooled_ols"][1], h=1)
            if res_dm["pvalue"] < 0.05:
                if res_dm["better"] == "a":
                    wins += 1
                else:
                    losses += 1
            else:
                ties += 1
        dm_wtl[m] = f"{wins}/{ties}/{losses}"

    # Macro-averaged conformal calibration curves (equal 1/K weight per task)
    calibration_curves: dict[str, list[dict[str, Any]]] = {}
    for m in ("pooled_ols", "fixed_effects", "anchor_cv", "group_dro", "hist_gbm"):
        if m not in models:
            continue
        per_task_curves = [
            conformal_calibration_curve(preds[m][0], y_te, preds[m][1], alphas=alphas)
            for _, y_te, preds in raw_by_task
        ]
        macro_rows = []
        for idx, a in enumerate(alphas):
            emp = float(np.mean([c[idx]["empirical"] for c in per_task_curves]))
            nom = round(1.0 - a, 3)
            macro_rows.append({
                "alpha": float(a),
                "nominal": nom,
                "empirical": round(emp, 4),
                "gap": round(emp - nom, 4),
                "mean_width": round(float(np.mean([c[idx]["mean_width"] for c in per_task_curves])), 4),
                "winkler": round(float(np.mean([c[idx]["winkler"] for c in per_task_curves])), 4),
            })
        calibration_curves[m] = macro_rows

    agg: dict[str, list[dict[str, Any]]] = {}
    for t in tasks:
        for m in t["models"]:
            agg.setdefault(m["model"], []).append(m)

    rng = np.random.default_rng(42)

    summary: list[dict[str, Any]] = []
    for model, items in agg.items():
        rmses = [x["ood_rmse"] for x in items]
        r2s = [x["ood_r2"] for x in items]
        diffs = task_rmse[model] - task_rmse["pooled_ols"] if "pooled_ols" in task_rmse else np.zeros(len(items))
        if len(diffs) >= 2:
            b_means = np.mean(diffs[rng.integers(0, len(diffs), size=(500, len(diffs)))], axis=1)
            ci_lo, ci_hi = float(np.percentile(b_means, 2.5)), float(np.percentile(b_means, 97.5))
        else:
            ci_lo, ci_hi = 0.0, 0.0
        w_p = dm_matrix.get(model, {}).get("pooled_ols", 1.0)
        mean_cov90 = float(np.mean([x["cov90"] for x in items]))
        mean_aci90 = float(np.mean([x.get("aci90", x["cov90"]) for x in items]))
        mean_aci_w = float(np.mean([x.get("aci_width90", x["width90"]) for x in items]))
        summary.append({
            "model": model,
            "mean_ood_rmse": round(float(np.mean(rmses)), 5),
            "mean_ood_r2": round(float(np.mean(r2s)), 5),
            "median_ood_r2": round(float(np.median(r2s)), 5),
            "mean_cov90": round(mean_cov90, 4),
            "mean_aci90": round(mean_aci90, 4),
            "aci_gain_pp": round((mean_aci90 - mean_cov90) * 100.0, 2),
            "mean_aci_width90": round(mean_aci_w, 4),
            "wilcoxon_p_vs_ols": w_p,
            "dm_wtl_vs_ols": dm_wtl.get(model, "0/0/0"),
            "rmse_diff_vs_ols_ci": [round(ci_lo, 4), round(ci_hi, 4)],
            "tasks": len(items),
        })
    summary.sort(key=lambda r: r["mean_ood_rmse"])

    aci_tasks: list[dict[str, Any]] = []
    for t in tasks:
        m_ols = next((x for x in t["models"] if x["model"] == "pooled_ols"), None)
        m_gbm = next((x for x in t["models"] if x["model"] == "hist_gbm"), None)
        if m_ols:
            aci_tasks.append({
                "task": t["task"],
                "n_test": t["n_test"],
                "ols_static90": m_ols["cov90"],
                "ols_aci90": m_ols.get("aci90", m_ols["cov90"]),
                "gbm_static90": m_gbm["cov90"] if m_gbm else None,
                "gbm_aci90": m_gbm.get("aci90", m_gbm["cov90"]) if m_gbm else None,
            })

    return {
        "tasks": tasks,
        "summary": summary,
        "dm_matrix": dm_matrix,
        "calibration_curves": calibration_curves,
        "aci_tasks": aci_tasks,
        "test_weighting": "equal_task_macro",
    }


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

    if (dd / "eu_hicp.csv").exists():
        eu = load_eu_hicp(dd / "eu_hicp.csv")
        r5 = discover_laws(
            eu,
            target="hicp_all",
            predictors=["hicp_energy", "hicp_food", "hicp_core", "lag_hicp_all"],
            env_col="eu_group",
            holdout_envs=["CEE"],
            max_terms=3,
            include_hinges=False,
        )
        out.append({"name": "eu_hicp_headline", "holdout": "CEE", "best": r5["best"].to_dict(), "pareto": [p.to_dict() for p in r5["pareto"]]})

    if (dd / "bis_dsr.csv").exists():
        dsr = load_bis_dsr(dd / "bis_dsr.csv")
        dsr_q = dsr[(dsr["quarter"] == 4) & dsr["fwd_gdp_growth"].between(-15, 15)]
        r6 = discover_laws(
            dsr_q,
            target="fwd_gdp_growth",
            predictors=["dsr_private", "dsr_household", "wb_inflation", "wb_real_rate"],
            env_col="era",
            holdout_envs=["2020_2026"],
            max_terms=3,
            include_hinges=True,
        )
        out.append({"name": "bis_dsr_growth", "holdout": "2020_2026", "best": r6["best"].to_dict(), "pareto": [p.to_dict() for p in r6["pareto"]]})

    if (dd / "bis_policy_rates.csv").exists():
        bis = load_bis_policy_rates(dd / "bis_policy_rates.csv")
        bis_f = bis[bis["policy_rate"].between(-2, 40) & bis["inflation"].between(-5, 40) & bis["gdp_growth"].between(-20, 20)]
        r7 = discover_laws(
            bis_f,
            target="policy_rate",
            predictors=["lag_policy_rate", "inflation", "gdp_growth"],
            env_col="econ_group",
            holdout_envs=["EM"],
            max_terms=3,
            include_hinges=True,
        )
        out.append({"name": "bis_taylor_rule", "holdout": "EM", "best": r7["best"].to_dict(), "pareto": [p.to_dict() for p in r7["pareto"]]})

    if (dd / "owid_co2_panel.csv").exists():
        co = load_owid_co2(dd / "owid_co2_panel.csv")
        co_f = co[co["d_log_co2_pc"].between(-40, 40) & co["d_log_gdp_pc"].between(-25, 25)]
        r8 = discover_laws(
            co_f,
            target="d_log_co2_pc",
            predictors=["d_log_gdp_pc", "log_gdp_pc", "energy_per_gdp"],
            env_col="period",
            holdout_envs=["2016-2025"],
            max_terms=3,
            include_hinges=False,
        )
        out.append({"name": "owid_emissions_growth", "holdout": "2016-2025", "best": r8["best"].to_dict(), "pareto": [p.to_dict() for p in r8["pareto"]]})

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

    # Spatial cross-sectional dependence, collinearity VIF, and Pesaran CCE vs FE comparison
    spatial_diags: list[dict[str, Any]] = []
    panel_checks: list[tuple[str, pd.DataFrame, str, list[str], str, str]] = [
        ("phillips_curve", wp_pc, "inflation", ["unemployment", "lag_inflation"], "iso3", "year"),
        ("okun_law", wp_okun, "d_unemployment", ["gdp_growth"], "iso3", "year"),
    ]
    if (dd / "india_states.csv").exists():
        ins = load_india_states(dd / "india_states.csv")
        panel_checks.append(("india_monsoon_gsdp", ins, "gsdp_growth", ["monsoon_rain_anom_pct", "temp_anom_c", "lag_log_gsdp"], "state", "year"))
    if (dd / "bis_policy_rates.csv").exists():
        panel_checks.append(("taylor_rule_global", bis_f, "policy_rate", ["lag_policy_rate", "inflation", "gdp_growth"], "bis_area", "year"))
    if (dd / "bis_eer_panel.csv").exists():
        panel_checks.append(("erpt_global", ee_f, "cpi_yoy", ["fx_dep_yoy", "lag_cpi_yoy"], "bis_area", "time_index"))
    if (dd / "bis_dsr.csv").exists():
        dsr = load_bis_dsr(dd / "bis_dsr.csv")
        dsr_q = dsr[(dsr["quarter"] == 4) & dsr["fwd_gdp_growth"].between(-15, 15)]
        panel_checks.append(("bis_dsr_growth_drag", dsr_q, "fwd_gdp_growth", ["dsr_private"], "bis_area", "year"))
    if (dd / "eu_hicp.csv").exists():
        eu_h = load_eu_hicp(dd / "eu_hicp.csv")
        panel_checks.append(("eu_hicp_energy_passthrough", eu_h, "hicp_all", ["hicp_energy", "hicp_core"], "geo", "year"))

    for pname, pdf, tgt, preds, ecol, tcol in panel_checks:
        try:
            cd = pesaran_cd_test(pdf, target=tgt, predictors=preds, entity_col=ecol, time_col=tcol, min_overlap=6, max_entities=60)
            vif = collinearity_diagnostics(pdf, preds)
            fe = fit_panel_fe(pdf, target=tgt, predictors=preds, entity_col=ecol, time_col=tcol, twoway=False, cluster="driscoll_kraay")
            cce = fit_cce(pdf, target=tgt, predictors=preds, entity_col=ecol, time_col=tcol, cluster="driscoll_kraay")
            try:
                mg = fit_ccemg(pdf, target=tgt, predictors=preds, entity_col=ecol, time_col=tcol)
                mg_coef, mg_se = round(float(mg["coef"][0]), 5), round(float(mg["se"][0]), 5)
            except ValueError:
                mg_coef, mg_se = None, None
            spatial_diags.append({
                "name": pname,
                "focus": preds[0],
                "cd_stat": cd["cd_stat"],
                "cd_pvalue": cd["pvalue"],
                "avg_abs_corr": cd["avg_abs_corr"],
                "dependent_5pct": cd["dependent_5pct"],
                "max_vif": round(float(max(vif["vif"].values())), 3),
                "cond_number": vif["condition_number"],
                "fe_coef": round(float(fe.coef[0]), 5),
                "fe_dk_se": round(float(fe.se[0]), 5),
                "cce_coef": round(float(cce["coef"][0]), 5),
                "cce_dk_se": round(float(cce["se"][0]), 5),
                "ccemg_coef": mg_coef,
                "ccemg_se": mg_se,
                "cce_shift_pct": round(float((cce["coef"][0] - fe.coef[0]) / max(abs(fe.coef[0]), 1e-6) * 100.0), 1),
            })
        except Exception:
            continue

    # Real-time macro revision auditing (Philadelphia Fed RTDSM 1966-2026 + India NAS rebase)
    revisions: dict[str, Any] = {"summaries": [], "audits": [], "series": []}
    if (dd / "rtdsm_vintages.csv").exists():
        rt = load_rtdsm_vintages(dd / "rtdsm_vintages.csv")
        for pfx in ("gdp_qoq", "defl_qoq", "cons_qoq"):
            revisions["summaries"].append(revision_summary(rt[f"{pfx}_first"], rt[f"{pfx}_final"], name=pfx))
        revisions["audits"].append(revision_audit(
            rt, "cons_qoq_first", ["gdp_qoq_first", "lag_cons_qoq_first"],
            target_final="cons_qoq_final", predictors_final=["gdp_qoq_final", "lag_cons_qoq_final"],
            name="us_cons_on_gdp_rtdsm",
        ))
        revisions["audits"].append(revision_audit(
            rt, "gdp_qoq_first", ["lag_gdp_qoq_first"],
            target_final="gdp_qoq_final", predictors_final=["lag_gdp_qoq_final"],
            name="us_gdp_ar1_rtdsm",
        ))
        revisions["audits"].append(revision_audit(
            rt, "defl_qoq_first", ["lag_defl_qoq_first"],
            target_final="defl_qoq_final", predictors_final=["lag_defl_qoq_final"],
            name="us_defl_ar1_rtdsm",
        ))
        rt_tail = rt.dropna(subset=["gdp_qoq_first", "gdp_qoq_final"]).tail(120)
        revisions["series"] = [
            {
                "date": str(row["date"]),
                "time_index": float(row["time_index"]),
                "first": round(float(row["gdp_qoq_first"]), 3),
                "final": round(float(row["gdp_qoq_final"]), 3),
                "rev": round(float(row["gdp_qoq_rev"]), 3),
            }
            for _, row in rt_tail.iterrows()
        ]
    if (dd / "india_rebase_gva.csv").exists():
        irg = load_india_rebase_gva(dd / "india_rebase_gva.csv")
        b_old = irg[irg["base_regime"].astype(str).str.contains("2011")]
        b_new = irg[irg["base_regime"].astype(str).str.contains("2022")]
        if len(b_old) >= 12 and len(b_new) >= 12:
            revisions["audits"].append(revision_audit(
                b_old, "gva_growth", ["deflator_inflation", "lag_gva_growth"],
                df_final=b_new, target_final="gva_growth", predictors_final=["deflator_inflation", "lag_gva_growth"],
                name="india_gva_rebase_2011_vs_2022",
            ))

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

    # Two-state Markov regime switching on flagship inflation series
    markov_regimes: list[dict[str, Any]] = []
    if (dd / "rtdsm_vintages.csv").exists():
        rt_m = load_rtdsm_vintages(dd / "rtdsm_vintages.csv").dropna(subset=["defl_qoq_final"])
        ms_us = markov_regime_switch_2state(rt_m["defl_qoq_final"].to_numpy(dtype=float))
        ms_us.pop("smoothed_prob_high", None)
        markov_regimes.append({"name": "us_rtdsm_deflator", "title": "US GDP deflator QoQ (1966-2026)", **ms_us})
    if (dd / "india_monthly.csv").exists():
        im_m = load_india_monthly(dd / "india_monthly.csv").dropna(subset=["cpi_general_infl"])
        ms_in = markov_regime_switch_2state(im_m["cpi_general_infl"].to_numpy(dtype=float))
        ms_in.pop("smoothed_prob_high", None)
        markov_regimes.append({"name": "india_headline_cpi", "title": "India headline CPI YoY (2013-2025)", **ms_in})

    return {
        "local_projections": irfs,
        "bai_perron": breaks,
        "quantile_profiles": quantiles,
        "spec_curves": spec_curves,
        "multiple_testing": fdr_table,
        "spatial_diagnostics": spatial_diags,
        "revisions": revisions,
        "markov_regimes": markov_regimes,
    }
