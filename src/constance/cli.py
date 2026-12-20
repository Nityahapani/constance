from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from constance import __version__
from constance.advanced_suite import run_advanced_econometrics_suite
from constance.api import audit_formula, format_records
from constance.atlas import write_atlas
from constance.autolaw import discover_laws
from constance.bench import (
    run_real_diagnostics_suite,
    run_real_discovery_suite,
    run_real_transfer_benchmark,
    run_synthetic_benchmark,
)
from constance.case_studies import run_case_studies
from constance.causality import granger_network
from constance.coint import engle_granger_coint
from constance.conformal import adaptive_conformal_intervals
from constance.counterfactual import simulate_shift
from constance.data import (
    DATA_DIR,
    fetch_bis_credit_gap,
    fetch_bis_dsr,
    fetch_bis_eer_panel,
    fetch_bis_long_cpi,
    fetch_bis_policy_rates,
    fetch_bis_property_prices,
    fetch_bis_total_credit,
    fetch_eu_hicp,
    fetch_eu_nuts3,
    fetch_india_monthly,
    fetch_india_rebase_gva,
    fetch_india_states,
    fetch_jst_macrohistory,
    fetch_owid_co2,
    fetch_rtdsm_vintages,
    fetch_us_counties,
    fetch_us_county_income,
    fetch_ust_yield_curve,
    fetch_wb_commodities,
    fetch_world_panel,
    load_bis_credit_gap,
    load_bis_dsr,
    load_bis_eer_panel,
    load_bis_long_cpi,
    load_bis_policy_rates,
    load_bis_property_prices,
    load_bis_total_credit,
    load_eu_hicp,
    load_eu_nuts3,
    load_india_monthly,
    load_india_rebase_gva,
    load_india_states,
    load_jst_macrohistory,
    load_owid_co2,
    load_rtdsm_vintages,
    load_us_counties,
    load_us_county_income,
    load_ust_yield_curve,
    load_wb_commodities,
    load_world_panel,
)
from constance.did import callaway_santanna, event_study, honest_did_bounds, sun_abraham
from constance.forecast import diebold_mariano_test
from constance.invariance import audit_law
from constance.laws import LawSpec, load_law_dir, validate_law_dir
from constance.lucasbench_v2 import score_submission
from constance.manifest import build_manifest, export_parquet_snapshots, verify_manifest
from constance.ols import fit_ols
from constance.panel import fit_cce, fit_ccemg, fit_panel_fe
from constance.phase import phase_diagram, rolling_slope
from constance.report import generate_research_brief
from constance.revisions import compare_snapshots, revision_audit, revision_summary
from constance.spatial import collinearity_diagnostics, pesaran_cd_test
from constance.statespace import tvp_regression
from constance.static_api import write_static_api
from constance.structural import hamilton_filter, hp_filter, markov_regime_switch_2state
from constance.svar import bvar_minnesota, svar_cholesky
from constance.synth import synthetic_control


def _apply_filters(df: pd.DataFrame, filters: dict[str, Any]) -> pd.DataFrame:
    out = df
    for key, val in filters.items():
        if key.endswith("_min"):
            col = key[:-4]
            if col in out.columns:
                out = out[out[col] >= float(val)]
        elif key.endswith("_max"):
            col = key[:-4]
            if col in out.columns:
                out = out[out[col] <= float(val)]
        elif key in out.columns:
            out = out[out[key] == val]
    return out


def _load_dataset(name: str, data_dir: Path) -> pd.DataFrame:
    if name == "world_panel":
        return load_world_panel(data_dir / "world_panel.csv")
    if name == "india_states":
        return load_india_states(data_dir / "india_states.csv")
    if name == "us_counties":
        return load_us_counties(data_dir / "us_counties.csv")
    if name == "eu_nuts3":
        return load_eu_nuts3(data_dir / "eu_nuts3.csv")
    if name == "india_rebase_gva":
        return load_india_rebase_gva(data_dir / "india_rebase_gva.csv")
    if name == "bis_policy_rates":
        return load_bis_policy_rates(data_dir / "bis_policy_rates.csv")
    if name == "india_monthly":
        return load_india_monthly(data_dir / "india_monthly.csv")
    if name == "bis_credit_gap":
        return load_bis_credit_gap(data_dir / "bis_credit_gap.csv")
    if name == "bis_long_cpi":
        return load_bis_long_cpi(data_dir / "bis_long_cpi.csv")
    if name == "bis_eer_panel":
        return load_bis_eer_panel(data_dir / "bis_eer_panel.csv")
    if name == "owid_co2_panel":
        return load_owid_co2(data_dir / "owid_co2_panel.csv")
    if name == "us_county_income":
        return load_us_county_income(data_dir / "us_county_income.csv")
    if name == "bis_dsr":
        return load_bis_dsr(data_dir / "bis_dsr.csv")
    if name == "eu_hicp":
        return load_eu_hicp(data_dir / "eu_hicp.csv")
    if name == "rtdsm_vintages":
        return load_rtdsm_vintages(data_dir / "rtdsm_vintages.csv")
    if name == "jst_macrohistory":
        return load_jst_macrohistory(data_dir / "jst_macrohistory.csv")
    if name == "bis_property_prices":
        return load_bis_property_prices(data_dir / "bis_property_prices.csv")
    if name == "bis_total_credit":
        return load_bis_total_credit(data_dir / "bis_total_credit.csv")
    if name == "wb_commodities_monthly":
        return load_wb_commodities(data_dir / "wb_commodities_monthly.csv")
    if name == "ust_yield_curve":
        return load_ust_yield_curve(data_dir / "ust_yield_curve.csv")
    raise ValueError(f"Unknown dataset: {name!r}")


def _audit_spec(spec: LawSpec, data_dir: Path) -> dict[str, Any]:
    df = _apply_filters(_load_dataset(spec.dataset, data_dir), spec.filters)
    res = audit_law(
        df,
        target=spec.target,
        predictors=spec.predictors,
        env_col=spec.env_col,
        name=spec.id,
        time_col=spec.time_col,
        expected_signs=spec.expected_signs,
        min_env_obs=spec.min_env_obs,
        icp_demean=spec.icp_demean,
    )
    out = res.to_dict()
    out["title"] = spec.title
    out["dataset"] = spec.dataset
    if spec.phase_col and spec.phase_col in df.columns:
        primary = spec.predictors[0]
        controls = spec.predictors[1:]
        exp_sign = spec.expected_signs.get(primary)
        try:
            out["phase"] = phase_diagram(
                df,
                target=spec.target,
                predictor=primary,
                regime_col=spec.phase_col,
                controls=controls,
                n_bins=spec.phase_bins,
                expected_sign=exp_sign,
            )
        except ValueError:
            out["phase"] = None
    if spec.shock:
        try:
            out["counterfactual"] = simulate_shift(
                df,
                target=spec.target,
                predictors=spec.predictors,
                env_col=spec.env_col,
                shocks=spec.shock,
                gamma=5.0,
                alpha=0.10,
            )
        except ValueError:
            out["counterfactual"] = None
    if spec.time_col and spec.time_col in df.columns:
        n_uniq = int(df[spec.time_col].nunique())
        win = 10 if n_uniq >= 20 else (6 if n_uniq >= 10 else 0)
        if win > 0:
            try:
                out["rolling"] = rolling_slope(
                    df,
                    target=spec.target,
                    predictor=spec.predictors[0],
                    time_col=spec.time_col,
                    controls=spec.predictors[1:],
                    window=win,
                    min_obs=15,
                )
            except ValueError:
                out["rolling"] = []
    return out


def _cmd_fetch(args: argparse.Namespace) -> int:
    out_dir = Path(args.data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.dataset in ("all", "world"):
        df_w = fetch_world_panel(out_dir / "world_panel.csv", start_year=args.start_year, end_year=args.end_year)
        print(f"world_panel: {len(df_w)} rows, {df_w['iso3'].nunique()} countries -> {out_dir / 'world_panel.csv'}")
    if args.dataset in ("all", "india"):
        df_i = fetch_india_states(out_dir / "india_states.csv", start_fy=args.india_start_fy, end_fy=args.india_end_fy)
        print(f"india_states: {len(df_i)} rows, {df_i['state'].nunique()} states -> {out_dir / 'india_states.csv'}")
    if args.dataset in ("all", "us"):
        df_u = fetch_us_counties(out_dir / "us_counties.csv", start_year=args.subnat_start_year, end_year=args.end_year)
        print(f"us_counties: {len(df_u)} rows, {df_u['fips'].nunique()} counties -> {out_dir / 'us_counties.csv'}")
    if args.dataset in ("all", "eu"):
        df_e = fetch_eu_nuts3(out_dir / "eu_nuts3.csv", start_year=args.subnat_start_year, end_year=min(args.end_year, 2024))
        print(f"eu_nuts3: {len(df_e)} rows, {df_e['geo'].nunique()} regions -> {out_dir / 'eu_nuts3.csv'}")
    if args.dataset in ("all", "rebase"):
        df_r = fetch_india_rebase_gva(out_dir / "india_rebase_gva.csv")
        print(f"india_rebase_gva: {len(df_r)} rows, {df_r['base_year'].nunique()} base years -> {out_dir / 'india_rebase_gva.csv'}")
    if args.dataset in ("all", "bis"):
        df_b = fetch_bis_policy_rates(out_dir / "bis_policy_rates.csv", world_panel_path=out_dir / "world_panel.csv")
        print(f"bis_policy_rates: {len(df_b)} rows, {df_b['bis_area'].nunique()} central banks -> {out_dir / 'bis_policy_rates.csv'}")
    if args.dataset in ("all", "india_monthly"):
        df_m = fetch_india_monthly(out_dir / "india_monthly.csv")
        print(f"india_monthly: {len(df_m)} rows -> {out_dir / 'india_monthly.csv'}")
    if args.dataset in ("all", "credit_gap"):
        df_cg = fetch_bis_credit_gap(out_dir / "bis_credit_gap.csv", world_panel_path=out_dir / "world_panel.csv")
        print(f"bis_credit_gap: {len(df_cg)} rows, {df_cg['bis_area'].nunique()} economies -> {out_dir / 'bis_credit_gap.csv'}")
    if args.dataset in ("all", "long_cpi"):
        df_lc = fetch_bis_long_cpi(out_dir / "bis_long_cpi.csv")
        print(f"bis_long_cpi: {len(df_lc)} rows, {df_lc['bis_area'].nunique()} economies -> {out_dir / 'bis_long_cpi.csv'}")
    if args.dataset in ("all", "eer"):
        df_ee = fetch_bis_eer_panel(out_dir / "bis_eer_panel.csv", long_cpi_path=out_dir / "bis_long_cpi.csv")
        print(f"bis_eer_panel: {len(df_ee)} rows, {df_ee['bis_area'].nunique()} economies -> {out_dir / 'bis_eer_panel.csv'}")
    if args.dataset in ("all", "co2"):
        df_co = fetch_owid_co2(out_dir / "owid_co2_panel.csv", world_panel_path=out_dir / "world_panel.csv")
        print(f"owid_co2_panel: {len(df_co)} rows, {df_co['iso3'].nunique()} countries -> {out_dir / 'owid_co2_panel.csv'}")
    if args.dataset in ("all", "us_income"):
        df_ui = fetch_us_county_income(out_dir / "us_county_income.csv")
        print(f"us_county_income: {len(df_ui)} rows, {df_ui['GeoFIPS'].nunique()} counties -> {out_dir / 'us_county_income.csv'}")
    if args.dataset in ("all", "dsr"):
        df_d = fetch_bis_dsr(out_dir / "bis_dsr.csv", world_panel_path=out_dir / "world_panel.csv")
        print(f"bis_dsr: {len(df_d)} rows, {df_d['bis_area'].nunique()} economies -> {out_dir / 'bis_dsr.csv'}")
    if args.dataset in ("all", "eu_hicp"):
        df_h = fetch_eu_hicp(out_dir / "eu_hicp.csv")
        print(f"eu_hicp: {len(df_h)} rows, {df_h['geo'].nunique()} economies -> {out_dir / 'eu_hicp.csv'}")
    if args.dataset in ("all", "rtdsm"):
        df_rt = fetch_rtdsm_vintages(out_dir / "rtdsm_vintages.csv")
        print(f"rtdsm_vintages: {len(df_rt)} rows -> {out_dir / 'rtdsm_vintages.csv'}")
    if args.dataset in ("all", "jst"):
        df_j = fetch_jst_macrohistory(out_dir / "jst_macrohistory.csv")
        print(f"jst_macrohistory: {len(df_j)} rows -> {out_dir / 'jst_macrohistory.csv'}")
    if args.dataset in ("all", "spp"):
        df_sp = fetch_bis_property_prices(out_dir / "bis_property_prices.csv", world_panel_path=out_dir / "world_panel.csv")
        print(f"bis_property_prices: {len(df_sp)} rows -> {out_dir / 'bis_property_prices.csv'}")
    if args.dataset in ("all", "tc"):
        df_tc = fetch_bis_total_credit(out_dir / "bis_total_credit.csv", world_panel_path=out_dir / "world_panel.csv")
        print(f"bis_total_credit: {len(df_tc)} rows -> {out_dir / 'bis_total_credit.csv'}")
    if args.dataset in ("all", "commodities"):
        df_cm = fetch_wb_commodities(out_dir / "wb_commodities_monthly.csv")
        print(f"wb_commodities_monthly: {len(df_cm)} rows -> {out_dir / 'wb_commodities_monthly.csv'}")
    if args.dataset in ("all", "ust"):
        df_us = fetch_ust_yield_curve(out_dir / "ust_yield_curve.csv")
        print(f"ust_yield_curve: {len(df_us)} rows -> {out_dir / 'ust_yield_curve.csv'}")
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    df = pd.read_csv(args.csv)
    predictors = [p.strip() for p in args.predictors.split(",") if p.strip()]
    res = audit_law(
        df,
        target=args.target,
        predictors=predictors,
        env_col=args.env_col,
        name=args.name,
        time_col=args.time_col,
    )
    payload = res.to_dict()
    if args.out:
        Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    else:
        print(json.dumps(payload, indent=2))
    return 0


def _cmd_discover(args: argparse.Namespace) -> int:
    df = pd.read_csv(args.csv)
    predictors = [p.strip() for p in args.predictors.split(",") if p.strip()]
    holdout = [h.strip() for h in args.holdout.split(",") if h.strip()] if args.holdout else None
    res = discover_laws(
        df,
        target=args.target,
        predictors=predictors,
        env_col=args.env_col,
        holdout_envs=holdout,
        max_terms=args.max_terms,
        include_interactions=args.interactions,
        include_ratios=args.ratios,
        include_logs=args.logs,
        include_hinges=args.hinges,
        n_bootstrap=args.bootstrap,
    )
    out = {
        "best": res["best"].to_dict(),
        "pareto": [x.to_dict() for x in res["pareto"]],
        "sympy_template": res["sympy_template"],
        "selection_freq": res["selection_freq"],
    }
    print(json.dumps(out, indent=2))
    return 0


def _cmd_phase(args: argparse.Namespace) -> int:
    df = pd.read_csv(args.csv)
    controls = [c.strip() for c in args.controls.split(",") if c.strip()] if args.controls else []
    res = phase_diagram(
        df,
        target=args.target,
        predictor=args.predictor,
        regime_col=args.regime_col,
        controls=controls,
        n_bins=args.bins,
    )
    print(json.dumps(res, indent=2))
    return 0


def _cmd_simulate(args: argparse.Namespace) -> int:
    df = pd.read_csv(args.csv)
    predictors = [p.strip() for p in args.predictors.split(",") if p.strip()]
    shocks = {}
    for pair in args.shock:
        k, v = pair.split("=", 1)
        shocks[k.strip()] = float(v.strip())
    res = simulate_shift(
        df,
        target=args.target,
        predictors=predictors,
        env_col=args.env_col,
        shocks=shocks,
        gamma=args.gamma,
        alpha=args.alpha,
        target_env=args.target_env,
        use_icp=args.use_icp,
    )
    print(json.dumps(res, indent=2))
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    res = run_synthetic_benchmark(seed=args.seed, n_per_env=args.n_per_env)
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    else:
        print(json.dumps(res, indent=2))
    return 0


def _cmd_validate_laws(args: argparse.Namespace) -> int:
    errs = validate_law_dir(args.laws_dir, data_dir=args.data_dir)
    if errs:
        for e in errs:
            print(f"ERROR: {e}")
        return 1
    specs = load_law_dir(args.laws_dir)
    print(f"ok: {len(specs)} law specs validated against {args.data_dir}")
    return 0


def _cmd_leaderboard(args: argparse.Namespace) -> int:
    res = run_real_transfer_benchmark(args.data_dir)
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    else:
        print(json.dumps(res, indent=2))
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    dest = generate_research_brief(args.results, args.out)
    print(f"wrote report: {dest}")
    return 0


def _cmd_cases(args: argparse.Namespace) -> int:
    res = run_case_studies(args.data_dir)
    text = json.dumps(res, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0


def _json_default(o: Any) -> Any:
    if hasattr(o, "tolist"):
        return o.tolist()
    if hasattr(o, "item"):
        return o.item()
    return str(o)


def _emit(obj: Any, out: str | None = None) -> int:
    text = json.dumps(obj, indent=2, default=_json_default)
    if out:
        Path(out).write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0


def _cmd_spatial(args: argparse.Namespace) -> int:
    df = pd.read_csv(args.csv)
    preds = [p.strip() for p in args.predictors.split(",") if p.strip()]
    cd = pesaran_cd_test(df, target=args.target, predictors=preds, entity_col=args.entity_col, time_col=args.time_col)
    vif = collinearity_diagnostics(df, preds)
    fe = fit_panel_fe(df, target=args.target, predictors=preds, entity_col=args.entity_col, time_col=args.time_col, cluster="driscoll_kraay")
    cce = fit_cce(df, target=args.target, predictors=preds, entity_col=args.entity_col, time_col=args.time_col, cluster="driscoll_kraay")
    ccemg = fit_ccemg(df, target=args.target, predictors=preds, entity_col=args.entity_col, time_col=args.time_col)
    return _emit({"pesaran_cd": cd, "collinearity": vif, "fe_dk": fe.to_dict(), "cce_dk": cce, "ccemg": ccemg}, args.out)


def _cmd_drift(args: argparse.Namespace) -> int:
    old_dir = Path(args.old_dir)
    new_dir = Path(args.new_dir)
    report: dict[str, Any] = {}
    for p in sorted(new_dir.glob("*.csv")):
        old_p = old_dir / p.name
        if old_p.exists():
            report[p.name] = compare_snapshots(pd.read_csv(old_p), pd.read_csv(p))
        else:
            report[p.name] = {"status": "new_file", "rows": int(len(pd.read_csv(p)))}
    return _emit(report, args.out)


def _cmd_filter(args: argparse.Namespace) -> int:
    df = pd.read_csv(args.csv)
    s = df[args.col].dropna().to_numpy(dtype=float)
    if args.method == "hp":
        res = hp_filter(s, lamb=args.lamb)
    elif args.method == "hamilton":
        res = hamilton_filter(s, h=args.h, p=args.p)
    else:
        res = markov_regime_switch_2state(s)
    return _emit(res, args.out)


def _cmd_formula(args: argparse.Namespace) -> int:
    df = pd.read_csv(args.csv)
    res = audit_formula(df, args.formula, time=args.time_col, name=args.name)
    if args.format == "json":
        return _emit(res.to_dict(), args.out)
    rows = [
        {
            "name": res.name,
            "verdict": res.verdict,
            "autonomy": round(float(res.autonomy_score), 3),
            "n_obs": res.n_obs,
            "n_envs": res.n_envs,
            "het_p": round(float(res.heterogeneity_p), 5),
            "icp": str(res.icp.estimate if res.icp else None),
        }
    ]
    text = format_records(rows, fmt=args.format)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0


def _cmd_compare_forecasts(args: argparse.Namespace) -> int:
    df = pd.read_csv(args.csv)[[args.target, args.pred_a, args.pred_b]].dropna()
    res = diebold_mariano_test(
        df[args.target].to_numpy(dtype=float),
        df[args.pred_a].to_numpy(dtype=float),
        df[args.pred_b].to_numpy(dtype=float),
        h=args.h,
        loss=args.loss,
    )
    return _emit(res, args.out)


def _cmd_did(args: argparse.Namespace) -> int:
    df = pd.read_csv(args.csv)
    es = event_study(df, outcome=args.outcome, unit_col=args.unit_col, time_col=args.time_col, cohort_col=args.cohort_col, min_lead=args.min_lead, max_lag=args.max_lag)
    sa = sun_abraham(df, outcome=args.outcome, unit_col=args.unit_col, time_col=args.time_col, cohort_col=args.cohort_col, min_lead=args.min_lead, max_lag=args.max_lag)
    hd = honest_did_bounds(es, post_horizon=-1, alpha=0.05)
    cs = callaway_santanna(df, outcome=args.outcome, unit_col=args.unit_col, time_col=args.time_col, cohort_col=args.cohort_col, n_boot=args.boot)
    return _emit({"event_study": es, "sun_abraham": sa, "honest_did": hd, "callaway_santanna": {k: v for k, v in cs.items() if k != "group_time"}}, args.out)


def _cmd_synth(args: argparse.Namespace) -> int:
    df = pd.read_csv(args.csv)
    res = synthetic_control(df, outcome=args.outcome, unit_col=args.unit_col, time_col=args.time_col, treated_unit=args.treated_unit, treat_time=args.treat_time, run_placebo=not args.no_placebo)
    return _emit(res, args.out)


def _cmd_coint(args: argparse.Namespace) -> int:
    df = pd.read_csv(args.csv)[[args.y, args.x]].dropna()
    res = engle_granger_coint(df[args.y].to_numpy(dtype=float), df[args.x].to_numpy(dtype=float))
    return _emit(res, args.out)


def _cmd_granger(args: argparse.Namespace) -> int:
    df = pd.read_csv(args.csv)
    vars_list = [v.strip() for v in args.vars.split(",") if v.strip()]
    res = granger_network(df, variables=vars_list, time_col=args.time_col, max_lag=args.max_lag)
    return _emit(res, args.out)


def _cmd_revisions(args: argparse.Namespace) -> int:
    df = pd.read_csv(args.csv)
    out: dict[str, Any] = {}
    if args.compare_csv:
        out["drift"] = compare_snapshots(df, pd.read_csv(args.compare_csv))
    if args.first and args.final:
        out["summary"] = revision_summary(df[args.first].to_numpy(dtype=float), df[args.final].to_numpy(dtype=float), name=args.name or args.first)
    if args.target_first and args.preds_first and args.target_final and args.preds_final:
        pf = [p.strip() for p in args.preds_first.split(",") if p.strip()]
        pl = [p.strip() for p in args.preds_final.split(",") if p.strip()]
        out["audit"] = revision_audit(df, args.target_first, pf, target_final=args.target_final, predictors_final=pl, name=args.name or args.target_first)
    return _emit(out, args.out)


def _cmd_manifest(args: argparse.Namespace) -> int:
    dd = Path(args.data_dir)
    mp = Path(args.manifest_path) if args.manifest_path else dd / "manifest.json"
    if args.verify:
        errs = verify_manifest(dd, mp)
        if errs:
            for e in errs:
                print(f"ERROR: {e}")
            return 1
        print(f"ok: manifest verified against {dd}")
        return 0
    if args.parquet_out:
        res = export_parquet_snapshots(dd, args.parquet_out)
        return _emit(res, args.out)
    m = build_manifest(dd, mp)
    print(f"wrote manifest: {mp} ({m['dataset_count']} datasets, {m['total_rows']} rows)")
    return 0


def _cmd_svar(args: argparse.Namespace) -> int:
    df = pd.read_csv(args.csv)
    cols = [c.strip() for c in args.vars.split(",") if c.strip()]
    arr = df[cols].dropna().to_numpy(dtype=float)
    if args.method == "bvar":
        res = bvar_minnesota(arr, p=args.p, names=cols, lam1=args.lam1, horizon=args.horizon)
    else:
        res = svar_cholesky(arr, p=args.p, names=cols, horizon=args.horizon, n_boot=args.boot)
    return _emit(res, args.out)


def _cmd_tvp(args: argparse.Namespace) -> int:
    df = pd.read_csv(args.csv)
    preds = [p.strip() for p in args.predictors.split(",") if p.strip()]
    sub = df[[args.target] + preds].dropna()
    res = tvp_regression(sub[preds].to_numpy(dtype=float), sub[args.target].to_numpy(dtype=float), names=preds)
    return _emit(res, args.out)


def _cmd_aci(args: argparse.Namespace) -> int:
    df = pd.read_csv(args.csv)
    preds = [p.strip() for p in args.predictors.split(",") if p.strip()]
    cols = list(dict.fromkeys([args.time_col, args.target] + preds))
    sub = df[cols].dropna().sort_values(args.time_col).reset_index(drop=True)
    cut = max(15, int(len(sub) * args.train_frac))
    tr, te = sub.iloc[:cut], sub.iloc[cut:]
    X_tr = tr[preds].to_numpy(dtype=float)
    y_tr = tr[args.target].to_numpy(dtype=float)
    X_te = te[preds].to_numpy(dtype=float)
    y_te = te[args.target].to_numpy(dtype=float)
    m = fit_ols(X_tr, y_tr, names=preds)
    b = pd.Series(m.coef[1:]).to_numpy(dtype=float)
    res_tr = y_tr - (m.coef[0] + X_tr @ b)
    pred_te = m.coef[0] + X_te @ b
    out = adaptive_conformal_intervals(res_tr, y_te, pred_te, alpha=args.alpha, gamma=args.gamma, window=args.window)
    return _emit(out, args.out)


def _cmd_advanced(args: argparse.Namespace) -> int:
    return _emit(run_advanced_econometrics_suite(args.data_dir), args.out)


def _cmd_score_submission(args: argparse.Namespace) -> int:
    res = score_submission(args.path, seed=args.seed, n_per_env=args.n_per_env)
    return _emit(res, args.out)


def _cmd_static_api(args: argparse.Namespace) -> int:
    results = json.loads(Path(args.results).read_text(encoding="utf-8"))
    idx = write_static_api(results, args.out_dir, manifest_path=args.manifest)
    print(f"wrote static API: {args.out_dir} ({idx['law_count']} laws)")
    return 0


def _cmd_atlas(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    specs = load_law_dir(args.laws_dir)
    audits = [_audit_spec(spec, data_dir) for spec in specs]
    bench = run_synthetic_benchmark(seed=args.seed, n_per_env=args.n_per_env) if (args.include_bench or args.include_all) else None
    real_board = run_real_transfer_benchmark(data_dir) if (args.include_leaderboard or args.include_all) else None
    discoveries = run_real_discovery_suite(data_dir) if (args.include_discover or args.include_all) else None
    diagnostics = run_real_diagnostics_suite(data_dir, audits=audits) if (args.include_diagnostics or args.include_all) else None
    cases = run_case_studies(data_dir) if (args.include_cases or args.include_all) else None
    advanced = run_advanced_econometrics_suite(data_dir) if (args.include_advanced or args.include_all) else None
    payload: dict[str, Any] = {
        "audits": audits,
        "bench": bench,
        "leaderboard": real_board,
        "discoveries": discoveries,
        "diagnostics": diagnostics,
        "cases": cases,
        "advanced": advanced,
    }
    manifest_p = data_dir / "manifest.json"
    manifest_obj = json.loads(manifest_p.read_text(encoding="utf-8")) if manifest_p.exists() else None
    dest = write_atlas(
        args.out,
        audits,
        bench=bench,
        leaderboard=real_board,
        discoveries=discoveries,
        diagnostics=diagnostics,
        cases=cases,
        advanced=advanced,
        manifest=manifest_obj,
    )
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(payload, indent=2, default=_json_default), encoding="utf-8")
    if args.api_out:
        write_static_api(payload, args.api_out, manifest_path=manifest_p if manifest_p.exists() else None)
    print(f"wrote atlas: {dest} ({len(audits)} laws)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="constance", description="Invariance testing for macroeconomic panels.")
    parser.add_argument("--version", action="version", version=f"constance {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_fetch = sub.add_parser("fetch", help="Download public macro panels (World Bank, MoSPI, NASA POWER, BEA, Eurostat).")
    p_fetch.add_argument(
        "--dataset",
        choices=["all", "world", "india", "us", "eu", "rebase", "bis", "india_monthly", "credit_gap", "long_cpi", "eer", "co2", "us_income", "dsr", "eu_hicp", "rtdsm", "jst", "spp", "tc", "commodities", "ust"],
        default="all",
    )
    p_fetch.add_argument("--data-dir", default=str(DATA_DIR))
    p_fetch.add_argument("--start-year", type=int, default=1970)
    p_fetch.add_argument("--end-year", type=int, default=2025)
    p_fetch.add_argument("--india-start-fy", type=int, default=2011)
    p_fetch.add_argument("--india-end-fy", type=int, default=2024)
    p_fetch.add_argument("--subnat-start-year", type=int, default=2012)
    p_fetch.set_defaults(func=_cmd_fetch)

    p_audit = sub.add_parser("audit", help="Run an invariance audit on a CSV panel.")
    p_audit.add_argument("--csv", required=True)
    p_audit.add_argument("--target", required=True)
    p_audit.add_argument("--predictors", required=True, help="Comma-separated column names.")
    p_audit.add_argument("--env-col", required=True)
    p_audit.add_argument("--time-col", default=None)
    p_audit.add_argument("--name", default=None)
    p_audit.add_argument("--out", default=None)
    p_audit.set_defaults(func=_cmd_audit)

    p_disc = sub.add_parser("discover", help="Search sparse invariant equations on a CSV panel.")
    p_disc.add_argument("--csv", required=True)
    p_disc.add_argument("--target", required=True)
    p_disc.add_argument("--predictors", required=True)
    p_disc.add_argument("--env-col", required=True)
    p_disc.add_argument("--holdout", default=None)
    p_disc.add_argument("--max-terms", type=int, default=3)
    p_disc.add_argument("--interactions", action="store_true")
    p_disc.add_argument("--ratios", action="store_true")
    p_disc.add_argument("--logs", action="store_true")
    p_disc.add_argument("--hinges", action="store_true")
    p_disc.add_argument("--bootstrap", type=int, default=0)
    p_disc.set_defaults(func=_cmd_discover)

    p_phase = sub.add_parser("phase", help="Compute slope stability across regime bins.")
    p_phase.add_argument("--csv", required=True)
    p_phase.add_argument("--target", required=True)
    p_phase.add_argument("--predictor", required=True)
    p_phase.add_argument("--regime-col", required=True)
    p_phase.add_argument("--controls", default="")
    p_phase.add_argument("--bins", type=int, default=5)
    p_phase.set_defaults(func=_cmd_phase)

    p_sim = sub.add_parser("simulate", help="Compare pooled OLS and anchor counterfactuals under a shock.")
    p_sim.add_argument("--csv", required=True)
    p_sim.add_argument("--target", required=True)
    p_sim.add_argument("--predictors", required=True)
    p_sim.add_argument("--env-col", required=True)
    p_sim.add_argument("--shock", action="append", required=True, help="var=delta (repeatable)")
    p_sim.add_argument("--gamma", type=float, default=5.0)
    p_sim.add_argument("--alpha", type=float, default=0.10)
    p_sim.add_argument("--target-env", default=None)
    p_sim.add_argument("--use-icp", action="store_true")
    p_sim.set_defaults(func=_cmd_simulate)

    p_bench = sub.add_parser("bench", help="Run synthetic LucasBench suite.")
    p_bench.add_argument("--seed", type=int, default=42)
    p_bench.add_argument("--n-per-env", type=int, default=120)
    p_bench.add_argument("--out", default=None)
    p_bench.set_defaults(func=_cmd_bench)

    p_lb = sub.add_parser("leaderboard", help="Run real-data zero-shot OOD transfer benchmark.")
    p_lb.add_argument("--data-dir", default=str(DATA_DIR))
    p_lb.add_argument("--out", default=None)
    p_lb.set_defaults(func=_cmd_leaderboard)

    p_rep = sub.add_parser("report", help="Generate Markdown research brief from results JSON.")
    p_rep.add_argument("--results", default="docs/results.json")
    p_rep.add_argument("--out", default="docs/RESEARCH_BRIEF.md")
    p_rep.set_defaults(func=_cmd_report)

    p_cases = sub.add_parser("case-studies", help="Run IT staggered DID, Sun-Abraham, HonestDiD, Synthetic India, Granger, PC, and cointegration studies.")
    p_cases.add_argument("--data-dir", default=str(DATA_DIR))
    p_cases.add_argument("--out", default=None)
    p_cases.set_defaults(func=_cmd_cases)

    p_sp = sub.add_parser("spatial", help="Run Pesaran CD test, VIF diagnostics, and FE-DK vs Pesaran CCE comparison.")
    p_sp.add_argument("--csv", required=True)
    p_sp.add_argument("--target", required=True)
    p_sp.add_argument("--predictors", required=True)
    p_sp.add_argument("--entity-col", required=True)
    p_sp.add_argument("--time-col", required=True)
    p_sp.add_argument("--out", default=None)
    p_sp.set_defaults(func=_cmd_spatial)

    p_dm = sub.add_parser("compare-forecasts", help="Harvey-Leybourne-Newbold Diebold-Mariano forecast comparison test.")
    p_dm.add_argument("--csv", required=True)
    p_dm.add_argument("--target", required=True)
    p_dm.add_argument("--pred-a", required=True)
    p_dm.add_argument("--pred-b", required=True)
    p_dm.add_argument("--h", type=int, default=1)
    p_dm.add_argument("--loss", choices=["mse", "mae"], default="mse")
    p_dm.add_argument("--out", default=None)
    p_dm.set_defaults(func=_cmd_compare_forecasts)

    p_did = sub.add_parser("did", help="Run TWFE event study, Sun-Abraham IW, HonestDiD bounds, and Callaway-Sant'Anna.")
    p_did.add_argument("--csv", required=True)
    p_did.add_argument("--outcome", required=True)
    p_did.add_argument("--unit-col", required=True)
    p_did.add_argument("--time-col", required=True)
    p_did.add_argument("--cohort-col", required=True)
    p_did.add_argument("--min-lead", type=int, default=-4)
    p_did.add_argument("--max-lag", type=int, default=4)
    p_did.add_argument("--boot", type=int, default=120)
    p_did.add_argument("--out", default=None)
    p_did.set_defaults(func=_cmd_did)

    p_syn = sub.add_parser("synth", help="Run Abadie synthetic control with in-space placebo RMSPE ratios.")
    p_syn.add_argument("--csv", required=True)
    p_syn.add_argument("--outcome", required=True)
    p_syn.add_argument("--unit-col", required=True)
    p_syn.add_argument("--time-col", required=True)
    p_syn.add_argument("--treated-unit", required=True)
    p_syn.add_argument("--treat-time", type=float, required=True)
    p_syn.add_argument("--no-placebo", action="store_true")
    p_syn.add_argument("--out", default=None)
    p_syn.set_defaults(func=_cmd_synth)

    p_co = sub.add_parser("coint", help="Run ADF and Engle-Granger cointegration check.")
    p_co.add_argument("--csv", required=True)
    p_co.add_argument("--y", required=True)
    p_co.add_argument("--x", required=True)
    p_co.add_argument("--out", default=None)
    p_co.set_defaults(func=_cmd_coint)

    p_gr = sub.add_parser("granger", help="Run BIC-selected pairwise Granger-causality network.")
    p_gr.add_argument("--csv", required=True)
    p_gr.add_argument("--vars", required=True)
    p_gr.add_argument("--time-col", required=True)
    p_gr.add_argument("--max-lag", type=int, default=3)
    p_gr.add_argument("--out", default=None)
    p_gr.set_defaults(func=_cmd_granger)

    p_rev = sub.add_parser("revisions", help="Real-time macro revision summary, slope-drift audit, or snapshot diff.")
    p_rev.add_argument("--csv", required=True)
    p_rev.add_argument("--first", default=None)
    p_rev.add_argument("--final", default=None)
    p_rev.add_argument("--target-first", default=None)
    p_rev.add_argument("--preds-first", default=None)
    p_rev.add_argument("--target-final", default=None)
    p_rev.add_argument("--preds-final", default=None)
    p_rev.add_argument("--compare-csv", default=None)
    p_rev.add_argument("--name", default=None)
    p_rev.add_argument("--out", default=None)
    p_rev.set_defaults(func=_cmd_revisions)

    p_drift = sub.add_parser("drift", help="Compare two snapshot directories of CSVs for row/cell drift.")
    p_drift.add_argument("--old-dir", required=True)
    p_drift.add_argument("--new-dir", required=True)
    p_drift.add_argument("--out", default=None)
    p_drift.set_defaults(func=_cmd_drift)

    p_flt = sub.add_parser("filter", help="Run HP, Hamilton, or 2-state Markov regime-switching filter on a CSV column.")
    p_flt.add_argument("--csv", required=True)
    p_flt.add_argument("--col", required=True)
    p_flt.add_argument("--method", choices=["hp", "hamilton", "markov"], default="hp")
    p_flt.add_argument("--lamb", type=float, default=1600.0)
    p_flt.add_argument("--h", type=int, default=8)
    p_flt.add_argument("--p", type=int, default=4)
    p_flt.add_argument("--out", default=None)
    p_flt.set_defaults(func=_cmd_filter)

    p_fml = sub.add_parser("formula", help="Run invariance audit with compact formula syntax: 'y ~ x1 + x2 | env'.")
    p_fml.add_argument("--csv", required=True)
    p_fml.add_argument("--formula", required=True)
    p_fml.add_argument("--time-col", default=None)
    p_fml.add_argument("--name", default=None)
    p_fml.add_argument("--format", choices=["json", "table", "csv", "md", "latex"], default="table")
    p_fml.add_argument("--out", default=None)
    p_fml.set_defaults(func=_cmd_formula)

    p_man = sub.add_parser("manifest", help="Build/verify SHA-256 dataset manifest or export Parquet snapshots.")
    p_man.add_argument("--data-dir", default=str(DATA_DIR))
    p_man.add_argument("--manifest-path", default=None)
    p_man.add_argument("--verify", action="store_true")
    p_man.add_argument("--parquet-out", default=None)
    p_man.add_argument("--out", default=None)
    p_man.set_defaults(func=_cmd_manifest)

    p_sv = sub.add_parser("svar", help="Run Cholesky SVAR or Minnesota-prior BVAR on a CSV time series.")
    p_sv.add_argument("--csv", required=True)
    p_sv.add_argument("--vars", required=True)
    p_sv.add_argument("--method", choices=["cholesky", "bvar"], default="cholesky")
    p_sv.add_argument("--p", type=int, default=2)
    p_sv.add_argument("--horizon", type=int, default=12)
    p_sv.add_argument("--boot", type=int, default=100)
    p_sv.add_argument("--lam1", type=float, default=0.2)
    p_sv.add_argument("--out", default=None)
    p_sv.set_defaults(func=_cmd_svar)

    p_tv = sub.add_parser("tvp", help="Run Time-Varying Parameter regression (Kalman + RTS smoother).")
    p_tv.add_argument("--csv", required=True)
    p_tv.add_argument("--target", required=True)
    p_tv.add_argument("--predictors", required=True)
    p_tv.add_argument("--out", default=None)
    p_tv.set_defaults(func=_cmd_tvp)

    p_ac = sub.add_parser("aci", help="Run Adaptive Conformal Inference (Gibbs-Candes 2021) on a chronological split.")
    p_ac.add_argument("--csv", required=True)
    p_ac.add_argument("--target", required=True)
    p_ac.add_argument("--predictors", required=True)
    p_ac.add_argument("--time-col", required=True)
    p_ac.add_argument("--train-frac", type=float, default=0.55)
    p_ac.add_argument("--alpha", type=float, default=0.10)
    p_ac.add_argument("--gamma", type=float, default=0.05)
    p_ac.add_argument("--window", type=int, default=60)
    p_ac.add_argument("--out", default=None)
    p_ac.set_defaults(func=_cmd_aci)

    p_adv = sub.add_parser("advanced", help="Run flagship v2.0 econometrics suite (SVAR, Proxy-SVAR, TVP, DFM, SDID, GMM, DML, ACI, PCMCI, SINDy).")
    p_adv.add_argument("--data-dir", default=str(DATA_DIR))
    p_adv.add_argument("--out", default=None)
    p_adv.set_defaults(func=_cmd_advanced)

    p_sc = sub.add_parser("score-submission", help="Score an external Estimator submission across all 42 LucasBench v2 worlds.")
    p_sc.add_argument("--path", required=True)
    p_sc.add_argument("--seed", type=int, default=42)
    p_sc.add_argument("--n-per-env", type=int, default=80)
    p_sc.add_argument("--out", default=None)
    p_sc.set_defaults(func=_cmd_score_submission)

    p_api = sub.add_parser("static-api", help="Generate static REST-like JSON API directory from results.json.")
    p_api.add_argument("--results", default="docs/results.json")
    p_api.add_argument("--out-dir", default="docs/api/v1")
    p_api.add_argument("--manifest", default="data/manifest.json")
    p_api.set_defaults(func=_cmd_static_api)

    p_val = sub.add_parser("validate-laws", help="Validate YAML specs against bundled dataset schemas.")
    p_val.add_argument("--laws-dir", default="laws")
    p_val.add_argument("--data-dir", default=str(DATA_DIR))
    p_val.set_defaults(func=_cmd_validate_laws)

    p_atlas = sub.add_parser("atlas", help="Build static HTML atlas from laws/ and data/.")
    p_atlas.add_argument("--laws-dir", default="laws")
    p_atlas.add_argument("--data-dir", default=str(DATA_DIR))
    p_atlas.add_argument("--out", default="docs/index.html")
    p_atlas.add_argument("--json-out", default=None)
    p_atlas.add_argument("--api-out", default=None)
    p_atlas.add_argument("--include-bench", action="store_true")
    p_atlas.add_argument("--include-leaderboard", action="store_true")
    p_atlas.add_argument("--include-discover", action="store_true")
    p_atlas.add_argument("--include-diagnostics", action="store_true")
    p_atlas.add_argument("--include-cases", action="store_true")
    p_atlas.add_argument("--include-advanced", action="store_true")
    p_atlas.add_argument("--include-all", action="store_true")
    p_atlas.add_argument("--seed", type=int, default=42)
    p_atlas.add_argument("--n-per-env", type=int, default=120)
    p_atlas.set_defaults(func=_cmd_atlas)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
