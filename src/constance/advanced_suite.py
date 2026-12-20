"""Live empirical suite for Phase 2 flagship econometrics (SVAR, BVAR, TVP, DFM, SDID, GMM, FLCI, DML, ACI, PCMCI, SINDy)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from constance.autolaw import discover_sindy_dynamics
from constance.causality import pcmci_invariant
from constance.conformal import adaptive_conformal_intervals
from constance.data import (
    DATA_DIR,
    load_india_monthly,
    load_jst_macrohistory,
    load_rtdsm_vintages,
    load_world_panel,
)
from constance.did import event_study
from constance.lucasbench_v2 import run_lucasbench_v2_leaderboard
from constance.ols import fit_ols
from constance.panel_causal import dml_cate, honest_did_flci, synthetic_did, system_gmm_ab
from constance.statespace import dynamic_factor_nowcast, tvp_regression
from constance.svar import bvar_minnesota, svar_cholesky, svar_proxy, svar_proxy_panel, svar_sign_restricted


def run_advanced_econometrics_suite(data_dir: Path | str | None = None) -> dict[str, Any]:
    """Run all v2.0 Phase 2 estimators on bundled official keyless snapshots."""
    dd = Path(data_dir) if data_dir else DATA_DIR
    out: dict[str, Any] = {}

    # 1. India monthly SVAR (Cholesky, Sign-restricted, BVAR) + PCMCI + SINDy
    if (dd / "india_monthly.csv").exists():
        ind = load_india_monthly(dd / "india_monthly.csv").sort_values("time_index").reset_index(drop=True)
        cols_v = ["cpi_general_infl", "iip_general_growth", "repo_rate"]
        sub = ind[cols_v].dropna().to_numpy(dtype=float)
        out["svar_india_cholesky"] = svar_cholesky(sub, p=2, names=cols_v, horizon=12, n_boot=80, seed=42)
        # Monetary tightening shock (shock_idx=2): raises repo_rate (0), lowers CPI inflation (h=2..4) and IIP (h=1)
        rules = {(0, 2, 2): 1, (1, 1, 2): -1, (2, 0, 2): -1}
        out["svar_india_sign"] = svar_sign_restricted(sub, sign_rules=rules, p=2, names=cols_v, horizon=12, n_draws=600, shock_idx=2, seed=42)
        out["bvar_india"] = bvar_minnesota(sub, p=2, names=cols_v, lam1=0.2, lam2=0.5, horizon=12)
        out["pcmci_india"] = pcmci_invariant(ind, variables=["cpi_food_infl", "cpi_misc_infl", "iip_general_growth", "repo_rate"], time_col="time_index", env_col="regime", max_lag=2, alpha=0.05)
        out["sindy_india"] = discover_sindy_dynamics(ind, state_cols=["cpi_general_infl", "iip_general_growth", "repo_rate"], env_col="regime", time_col="time_index", max_terms=2)

    # 2. US RTDSM TVP-Regression + DFM Nowcast + ACI Conformal
    if (dd / "rtdsm_vintages.csv").exists():
        rt = load_rtdsm_vintages(dd / "rtdsm_vintages.csv").sort_values("time_index").reset_index(drop=True)
        s = rt[["time_index", "defl_qoq_final", "lag_defl_qoq_final", "gdp_qoq_final"]].dropna()
        out["tvp_us_deflator"] = tvp_regression(
            s[["lag_defl_qoq_final", "gdp_qoq_final"]].to_numpy(dtype=float),
            s["defl_qoq_final"].to_numpy(dtype=float),
            names=["lag_defl", "gdp_qoq"],
        )
        out["tvp_us_deflator"]["time_index"] = s["time_index"].round(2).tolist()
        out["dfm_us_gdp_nowcast"] = dynamic_factor_nowcast(
            rt,
            target_col="gdp_qoq_final",
            feature_cols=["gdp_qoq_first", "cons_qoq_first", "defl_qoq_first", "lag_gdp_qoq_final"],
            time_col="time_index",
            n_factors=1,
            test_frac=0.25,
        )
        # ACI conformal proof on chronological split of RTDSM deflator
        cut = int(len(s) * 0.55)
        tr_s, te_s = s.iloc[:cut], s.iloc[cut:]
        X_tr = tr_s[["lag_defl_qoq_final", "gdp_qoq_final"]].to_numpy(dtype=float)
        y_tr = tr_s["defl_qoq_final"].to_numpy(dtype=float)
        X_te = te_s[["lag_defl_qoq_final", "gdp_qoq_final"]].to_numpy(dtype=float)
        y_te = te_s["defl_qoq_final"].to_numpy(dtype=float)
        m = fit_ols(X_tr, y_tr, names=["lag_defl", "gdp_qoq"])
        b = np.asarray(m.coef[1:], dtype=float)
        res_tr = y_tr - (m.coef[0] + X_tr @ b)
        pred_te = m.coef[0] + X_te @ b
        out["aci_rtdsm_deflator"] = adaptive_conformal_intervals(res_tr, y_te, pred_te, alpha=0.10, gamma=0.05, window=60)

    # 3. JST 150-year Proxy-SVAR (using JSTtrilemmaIV!) + System GMM + TVP Phillips + DML CATE
    if (dd / "jst_macrohistory.csv").exists():
        jst = load_jst_macrohistory(dd / "jst_macrohistory.csv")
        # US Proxy-SVAR with external Jorda-Schularick-Taylor trilemma IV
        us = jst[(jst["iso"] == "USA") & jst["inflation"].between(-20, 30) & jst["gdp_growth"].between(-20, 20)].sort_values("year")
        ps = us[["stir", "inflation", "gdp_growth", "JSTtrilemmaIV"]].dropna()
        if len(ps) >= 35:
            out["proxy_svar_us_jst"] = svar_proxy(
                ps[["stir", "inflation", "gdp_growth"]].to_numpy(dtype=float),
                ps["JSTtrilemmaIV"].to_numpy(dtype=float),
                shock_idx=0,
                p=2,
                names=["stir", "inflation", "gdp_growth"],
                horizon=10,
            )
        # Pooled 18-economy Panel Proxy-SVAR (within-entity FE + Anderson-Rubin 95% CIs)
        p_sub = jst[jst["inflation"].between(-20, 30) & jst["gdp_growth"].between(-20, 20)]
        try:
            out["proxy_svar_panel_jst"] = svar_proxy_panel(
                p_sub,
                vars_cols=["stir", "inflation", "gdp_growth"],
                instrument_col="JSTtrilemmaIV",
                entity_col="iso",
                time_col="year",
                shock_idx=0,
                p=2,
                horizon=10,
            )
        except Exception as exc:
            out["proxy_svar_panel_jst"] = {"error": str(exc)}
        # Dynamic panel Arellano-Bond GMM: 1-lag baseline, 1-lag collapsed, and 2-lag collapsed
        gmm_sub = jst[jst["inflation"].between(-20, 30) & jst["gdp_growth"].between(-20, 20)].copy()
        gmm_sub = gmm_sub.sort_values(["iso", "year"])
        gmm_sub["lag2_inflation"] = gmm_sub.groupby("iso")["inflation"].shift(2)
        try:
            out["gmm_jst_inflation"] = system_gmm_ab(
                gmm_sub,
                target="inflation",
                predictors=["lag_inflation", "gdp_growth"],
                entity_col="iso",
                time_col="year",
                max_lag_iv=3,
                collapse=False,
            )
            out["gmm_jst_inflation_collapsed"] = system_gmm_ab(
                gmm_sub,
                target="inflation",
                predictors=["lag_inflation", "gdp_growth"],
                entity_col="iso",
                time_col="year",
                max_lag_iv=3,
                collapse=True,
            )
            out["gmm_jst_inflation_ar2"] = system_gmm_ab(
                gmm_sub,
                target="inflation",
                predictors=["lag_inflation", "lag2_inflation", "gdp_growth"],
                entity_col="iso",
                time_col="year",
                max_lag_iv=3,
                collapse=True,
            )
        except Exception as exc:
            out["gmm_jst_inflation"] = {"error": str(exc)}
        # DML CATE: effect of credit growth on forward GDP growth, moderated by debt/GDP
        dml_sub = jst[jst["fwd_gdp_growth"].between(-20, 20) & jst["credit_growth"].between(-30, 60) & (jst["lag_debtgdp"] < 250)]
        out["dml_jst_credit_growth"] = dml_cate(
            dml_sub,
            y_col="fwd_gdp_growth",
            treat_col="credit_growth",
            controls=["lag_gdp_growth", "lag_inflation", "lag_stir", "lag_debtgdp"],
            mod_col="lag_debtgdp",
            n_folds=5,
            seed=42,
        )

    # 4. Inflation-targeting Synthetic DiD + HonestDiD FLCI (Delta^SD)
    if (dd / "world_panel.csv").exists():
        wp = load_world_panel(dd / "world_panel.csv")
        from constance.case_studies import IT_ADOPTION_YEARS

        sub_wp = wp[wp["inflation"].between(-10, 50) & wp["year"].between(1980, 2023)].copy()
        sub_wp["cohort"] = sub_wp["iso3"].map(IT_ADOPTION_YEARS).fillna(0).astype(int)
        try:
            es = event_study(sub_wp, outcome="inflation", unit_col="iso3", time_col="year", cohort_col="cohort", min_lead=-4, max_lag=4)
            out["honest_did_flci_it"] = honest_did_flci(es, post_horizon=-1, alpha=0.05)
        except Exception as exc:
            out["honest_did_flci_it"] = {"error": str(exc)}
        try:
            # Classic 1995-2002 adopters vs never-treated balanced panel
            sd_sub = sub_wp[sub_wp["year"].between(1985, 2012) & ((sub_wp["cohort"] == 0) | (sub_wp["cohort"].between(1995, 2002)))]
            out["synthetic_did_it"] = synthetic_did(sd_sub, outcome="inflation", unit_col="iso3", time_col="year", cohort_col="cohort", treat_time=2002, n_placebo=60, seed=42)
        except Exception as exc:
            out["synthetic_did_it"] = {"error": str(exc)}

    # 5. Full LucasBench v2 42-world leaderboard across all 9 baselines
    out["lucasbench_v2"] = run_lucasbench_v2_leaderboard(seed=42, n_per_env=80)

    return out
