from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _fmt(val: Any) -> str:
    if val is None:
        return "n/a"
    try:
        f = float(val)
        return str(int(round(f))) if abs(f - round(f)) < 1e-6 else f"{f:.2f}"
    except Exception:
        return str(val)


def generate_research_brief(
    results_path: Path | str = Path("docs/results.json"),
    out_path: Path | str = Path("docs/RESEARCH_BRIEF.md"),
) -> Path:
    """Compile a self-contained Markdown working-paper brief strictly from docs/results.json."""
    data = json.loads(Path(results_path).read_text(encoding="utf-8"))
    audits = data.get("audits", [])
    diag = data.get("diagnostics") or {}
    cases = data.get("cases") or {}
    lb = data.get("leaderboard") or {}
    bench = data.get("bench") or {}
    discs = data.get("discoveries") or []

    n_laws = len(audits)
    verdicts: dict[str, int] = {}
    for a in audits:
        verdicts[a["verdict"]] = verdicts.get(a["verdict"], 0) + 1
    fdr_rows = diag.get("multiple_testing", [])
    n_fdr = sum(1 for r in fdr_rows if r["reject_fdr_05"])
    flips = [a for a in audits if a.get("counterfactual") and a["counterfactual"]["sign_disagreement"]]

    lines: list[str] = [
        "# Empirical Invariance of Macroeconomic Relationships",
        "",
        "*Auto-generated from `docs/results.json` by `constance report`.*",
        "",
        "## 1. Summary",
        "",
        f"This brief audits **{n_laws} macroeconomic relationships** across **{len({a.get('dataset','') for a in audits})} official keyless datasets** "
        f"(World Bank, BIS, Philadelphia Fed RTDSM, US Treasury, JST Macrohistory, US BEA, Eurostat, MoSPI eSankhyiki, NASA POWER, and Our World in Data).",
        "",
        "- Verdict distribution: " + ", ".join(f"`{k}`: {v}" for k, v in sorted(verdicts.items())) + ".",
        f"- Multiple testing (Benjamini-Hochberg on slope heterogeneity): **{n_fdr} / {len(fdr_rows)}** reject homogeneity at FDR < 5%.",
        f"- Sign flips between pooled OLS and Anchor regression (`gamma=5`): **{len(flips)}** (" + ", ".join(f"`{a['name']}`" for a in flips) + ").",
        "",
        "## 2. Highest- and Lowest-Scoring Relationships",
        "",
        "| Law | Dataset | Verdict | Score | n | LOEO R2 | Sup-Wald Break | ICP |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    ranked = sorted(audits, key=lambda x: -x["autonomy_score"])
    for a in ranked[:10] + ranked[-5:]:
        brk = _fmt(a["break_test"]["break_value"]) if a.get("break_test") else "n/a"
        icp = a["icp"]["status"] if a.get("icp") else "n/a"
        lines.append(
            f"| `{a['name']}` | `{a.get('dataset', '')}` | {a['verdict']} | {a['autonomy_score']:.2f} | "
            f"{a['n_obs']} | {a['loeo_r2_mean']:+.3f} | {brk} | {icp} |"
        )

    if diag.get("bai_perron"):
        lines += [
            "",
            "## 3. Multi-Break Timelines (Bai-Perron, BIC-selected)",
            "",
            "| Series | n | Breaks | Dates |",
            "| --- | ---: | ---: | --- |",
        ]
        for b in diag["bai_perron"]:
            ds = ", ".join(_fmt(x) for x in b["breaks"]) or "none"
            lines.append(f"| {b['title']} | {b['n_obs']} | {b['optimal_breaks']} | {ds} |")

    if diag.get("markov_regimes"):
        lines += [
            "",
            "### Two-State Gaussian Markov Regimes",
            "",
            "| Series | Low Mean (SD) | High Mean (SD) | Exp. Dur. (Low/High) | High Share | BIC |",
            "| --- | --- | --- | --- | ---: | ---: |",
        ]
        for mr in diag["markov_regimes"]:
            lines.append(
                f"| {mr['title']} | {mr['means'][0]:+.2f} ({mr['stds'][0]:.2f}) | "
                f"{mr['means'][1]:+.2f} ({mr['stds'][1]:.2f}) | "
                f"{mr['expected_durations'][0]:.1f} / {mr['expected_durations'][1]:.1f} | "
                f"{mr['regime_share_high'] * 100:.1f}% | {mr['bic']:.1f} |"
            )

    if diag.get("local_projections"):
        lines += ["", "## 4. Dynamic Responses (Jorda Local Projections)", ""]
        for irf in diag["local_projections"]:
            pts = irf["points"]
            if irf.get("state_dependent") and len(pts) >= 4:
                p3 = next((p for p in pts if p["h"] == 3), pts[-1])
                lines.append(
                    f"- **{irf['title']}**: at horizon `h={p3['h']}`, {irf.get('state0_label', 'S0')} = `{p3['state0_coef']:+.4f}` "
                    f"vs {irf.get('state1_label', 'S1')} = `{p3['state1_coef']:+.4f}` (`diff p = {p3['diff_pvalue']:.6f}`)."
                )
            elif len(pts) >= 2:
                p0, p1 = pts[0], pts[min(1, len(pts) - 1)]
                lines.append(
                    f"- **{irf['title']}**: `h=0` = `{p0['coef']:+.4f}` (`p={p0['pvalue']:.4f}`), "
                    f"`h={p1['h']}` = `{p1['coef']:+.4f}` (`p={p1['pvalue']:.4f}`)."
                )

    if diag.get("quantile_profiles"):
        lines += [
            "",
            "## 5. Tail vs Median Stability (Quantile Invariance)",
            "",
            "| Relationship | Environments | Tail Instability Ratio | Warning (>=2.0) |",
            "| --- | ---: | ---: | --- |",
        ]
        for q in diag["quantile_profiles"]:
            lines.append(f"| `{q['name']}` | {q['n_envs']} | {q['tail_instability_ratio']:.2f} | {'yes' if q['tail_warning'] else 'no'} |")

    if diag.get("spec_curves"):
        lines += [
            "",
            "## 6. Specification Curve Summaries",
            "",
            "| Law | Specs | Median Coef | IQR | Same Sign | p < 0.05 |",
            "| --- | ---: | ---: | --- | ---: | ---: |",
        ]
        for s in diag["spec_curves"]:
            lines.append(
                f"| `{s['name']}` | {s['n_specs']} | {s['median_coef']:+.4f} | "
                f"[{s['iqr'][0]:.4f}, {s['iqr'][1]:.4f}] | {s['share_same_sign'] * 100:.0f}% | {s['share_sig_5pct'] * 100:.0f}% |"
            )

    if cases:
        es = cases.get("it_did_event_study", {})
        sa = cases.get("it_did_sun_abraham", {})
        hd = (cases.get("it_did_honest_did") or {}).get("avg_post", {})
        cs = cases.get("it_did_callaway_santanna", {})
        si = cases.get("synth_india_fit", {})
        lines += [
            "",
            "## 7. Policy Case Studies, HonestDiD, and Cointegration",
            "",
            f"- **Inflation targeting staggered DID**: `n={es.get('n_obs')}`, `units={es.get('n_entities')}`, "
            f"Callaway-Sant'Anna `ATT = {cs.get('overall_att')}` (`se={cs.get('overall_se')}`, `p={cs.get('overall_pvalue')}`), "
            f"Sun-Abraham IW `ATT = {sa.get('overall_att')}` (`se={sa.get('overall_se')}`, `p={sa.get('overall_pvalue')}`), "
            f"event-study `pretrend_p = {es.get('pretrend_pvalue')}`, HonestDiD breakdown **`M* = {hd.get('breakdown_m_exact')}`**.",
            f"- **Synthetic India (2015 FIT)**: `donors={si.get('n_donors')}`, `pre_rmspe={si.get('pre_rmspe')}`, "
            f"`post_rmspe={si.get('post_rmspe')}`, `post_mean_gap={si.get('post_mean_gap')}`, `placebo_p={si.get('placebo_pvalue')}`.",
        ]
        gm = cases.get("granger_india_monthly") or {}
        if gm.get("edges"):
            top_g = "; ".join(f"`{e['cause']} -> {e['effect']}` (p={e['pvalue']:.4f})" for e in gm["edges"][:4])
            lines.append(f"- **India monthly Granger network**: {top_g}.")
        coint = cases.get("cointegration", [])
        if coint:
            bad = [c["name"] for c in coint if not c["cointegrated_5pct"]]
            good = [c["name"] for c in coint if c["cointegrated_5pct"]]
            lines.append(f"- **Cointegration (5% Engle-Granger)**: passed = {good}; failed = {bad}.")

    if diag.get("spatial_diagnostics"):
        lines += [
            "",
            "## 8. Cross-Sectional Dependence (Pesaran CD), VIF, and CCEP / CCEMG vs FE",
            "",
            "| Law | Focus | CD Stat | avg |rho| | CD 5% | max VIF | FE (DK SE) | CCEP (DK SE) | CCEMG (SE) | CCEP Shift |",
            "| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for s in diag["spatial_diagnostics"]:
            mg_txt = f"{s['ccemg_coef']:+.4f} ({s['ccemg_se']:.4f})" if s.get("ccemg_coef") is not None else "n/a"
            lines.append(
                f"| `{s['name']}` | `{s['focus']}` | {s['cd_stat']:.2f} | {s['avg_abs_corr']:.3f} | "
                f"{'yes' if s['dependent_5pct'] else 'no'} | {s['max_vif']:.2f} | "
                f"{s['fe_coef']:+.4f} ({s['fe_dk_se']:.4f}) | {s['cce_coef']:+.4f} ({s['cce_dk_se']:.4f}) | "
                f"{mg_txt} | {s['cce_shift_pct']:+.1f}% |"
            )

    revs = diag.get("revisions") or {}
    if revs.get("summaries") or revs.get("audits"):
        lines += [
            "",
            "## 9. Real-Time Macro Revision Auditing (Philadelphia Fed RTDSM & India Rebase)",
            "",
            "| Series | n | Mean Rev | Bias p | MAE | RMSE | corr(init) | corr(final) | Sign Flip | Type |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
        for r in revs.get("summaries", []):
            lines.append(
                f"| `{r['name']}` | {r['n_obs']} | {r['mean_rev']:+.4f} | {r['bias_pvalue']:.4f} | "
                f"{r['mae_rev']:.4f} | {r['rmse_rev']:.4f} | {r['corr_with_initial']:+.3f} | {r['corr_with_final']:+.3f} | "
                f"{r['sign_flip_rate'] * 100:.1f}% | {r['mankiw_shapiro_type']} |"
            )
        if revs.get("audits"):
            lines += [
                "",
                "| Revision Audit | Predictor | Beta First | Beta Final | Delta | Wald p | Flip | R2 Shift |",
                "| --- | --- | ---: | ---: | ---: | ---: | --- | --- |",
            ]
            for ra in revs["audits"]:
                for pr in ra.get("predictors", []):
                    lines.append(
                        f"| `{ra['name']}` | `{pr['predictor_first']}` | {pr['coef_first']:+.4f} | {pr['coef_final']:+.4f} | "
                        f"{pr['delta']:+.4f} | {pr['pvalue']:.4f} | {'yes' if pr['sign_flip'] else 'no'} | "
                        f"{ra['r2_first']:.3f} -> {ra['r2_final']:.3f} |"
                    )

    if discs:
        lines += ["", "## 10. Equations Discovered by AutoLaw", ""]
        for d in discs:
            b = d["best"]
            lines.append(
                f"- **{d['name']}** (holdout `{d['holdout']}`): `{b['expression']}` "
                f"(RMSE = `{b['holdout_rmse']}`, R2 = `{b['holdout_r2']}`)."
            )

    if lb.get("summary"):
        lines += [
            "",
            f"## 11. Real-Data Zero-Shot OOD Leaderboard ({len(lb.get('tasks', []))} tasks, equal task weight)",
            "",
            "| Model | Mean OOD RMSE | Mean OOD R2 | Median R2 | Static 90% | ACI 90% | ACI d(pp) | Wilcoxon p | DM W/T/L | 95% CI (dRMSE) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
        ]
        for r in lb["summary"]:
            lines.append(
                f"| `{r['model']}` | {r['mean_ood_rmse']:.4f} | {r['mean_ood_r2']:+.4f} | "
                f"{r.get('median_ood_r2', 0.0):+.4f} | {r['mean_cov90']:.3f} | "
                f"{r.get('mean_aci90', r['mean_cov90']):.3f} | {r.get('aci_gain_pp', 0.0):+.2f} | "
                f"{r.get('wilcoxon_p_vs_ols', 1.0):.4f} | {r.get('dm_wtl_vs_ols', '0/0/0')} | "
                f"{r.get('rmse_diff_vs_ols_ci', [0, 0])} |"
            )

    if lb.get("calibration_curves"):
        lines += ["", "### Conformal Coverage Calibration (Macro-Averaged 1/K per Task)", "", "| Model | 50% | 70% | 80% | 90% | 95% |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for m, rows in lb["calibration_curves"].items():
            vals = {round(r["nominal"], 2): r["empirical"] * 100 for r in rows}
            lines.append(f"| `{m}` | {vals.get(0.5, 0):.1f}% | {vals.get(0.7, 0):.1f}% | {vals.get(0.8, 0):.1f}% | {vals.get(0.9, 0):.1f}% | {vals.get(0.95, 0):.1f}% |")

    if bench.get("summary"):
        lines += [
            "",
            f"## 12. Synthetic LucasBench ({len(bench.get('worlds', []))} worlds)",
            "",
            "| Model | Mean OOD RMSE | Mean OOD R2 | Median R2 | Skill (clip) | Mean Parent F1 |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in bench["summary"]:
            f1 = f"{r['mean_parent_f1']:.3f}" if r.get("mean_parent_f1") is not None else "n/a"
            lines.append(
                f"| `{r['model']}` | {r['mean_holdout_rmse']:.4f} | {r['mean_holdout_r2']:+.4f} | "
                f"{r.get('median_holdout_r2', 0.0):+.4f} | {r.get('mean_skill_score', 0.0):+.4f} | {f1} |"
            )

    lines += [
        "",
        "## 13. Assumptions and Limitations",
        "",
        "- **Pooled vs task-balanced leaderboard tests:** earlier versions pooled raw OOD rows where `us_counties` accounted for 46.3% of observations; `v1.2.0` uses equal-weight (`1/K`) task-level Wilcoxon signed-rank tests, per-task HLN Diebold-Mariano win/tie/loss counts, and macro-averaged conformal calibration.",
        "- **`icp` vs `icp_robust`:** standard `icp` assumes IID residuals and can over-reject under serial or cross-sectional dependence; use `icp_robust` (KS + moving-block bootstrap) when Pesaran CD or HAC diagnostics trigger.",
        "- **`fit_cce` vs `fit_ccemg`:** `CCEP` assumes homogeneous slopes across entities; `CCEMG` relaxes homogeneity at the cost of requiring longer per-entity histories.",
        "- **`honest_did_bounds`:** implements a relative-magnitude `Delta^RM(M)` bound using the maximum consecutive pre-trend jump rather than full covariance-matrix FLCI optimization.",
        "- **`unidentified` verdicts:** reflect genuine ambiguity (multiple non-overlapping invariant sets or fewer than two environments meeting `min_env_obs`), not software errors.",
    ]

    adv = data.get("advanced") or {}
    if adv:
        lines += ["", "## 14. Flagship Econometrics (SVAR, Proxy-SVAR, TVP, DFM, SDID, GMM, FLCI, DML, ACI, PCMCI, SINDy)", ""]
        if adv.get("svar_india_cholesky"):
            sc = adv["svar_india_cholesky"]
            lines.append(f"- **India Cholesky SVAR(`p={sc['p']}`, `n={sc['n_obs']}`)**: stable=`{sc['stable']}` (`max_eig={sc['max_eig']}`), AIC=`{sc['aic']}`, BIC=`{sc['bic']}`.")
        if adv.get("svar_india_sign"):
            ss = adv["svar_india_sign"]
            lines.append(f"- **India Sign-Restricted SVAR (RWZ Haar QR)**: accepted **`{ss['n_accepted']}/{ss['n_draws']}`** (`{ss['acceptance_rate'] * 100:.1f}%`).")
        if adv.get("proxy_svar_us_jst"):
            ps = adv["proxy_svar_us_jst"]
            lines.append(f"- **US 150-year Proxy-SVAR (`JSTtrilemmaIV`)**: `n={ps['n_obs']}`, first-stage `F={ps['first_stage_f']}` (`p={ps['first_stage_p']}`, weak_iv=`{ps['weak_iv_warning']}`).")
        if adv.get("proxy_svar_panel_jst") and "first_stage_f" in adv["proxy_svar_panel_jst"]:
            pp = adv["proxy_svar_panel_jst"]
            lines.append(f"- **Pooled 18-Economy Panel Proxy-SVAR (`JSTtrilemmaIV`, entity FE + AR 95% CI)**: `n={pp['n_obs']}`, `entities={pp['n_entities']}`, first-stage `F={pp['first_stage_f']}` (`p={pp['first_stage_p']}`, weak_iv=`{pp['weak_iv_warning']}`), `impact={pp['impact_vector']}`, `AR95={pp['ar_ci_95']}`.")
        if adv.get("bvar_india"):
            bv = adv["bvar_india"]
            lines.append(f"- **India Minnesota BVAR (`lam1={bv['lam1']}`)**: stable=`{bv['stable']}` (`max_eig={bv['max_eig']}`), RMSE={bv['in_sample_rmse']}.")
        if adv.get("tvp_us_deflator"):
            tv = adv["tvp_us_deflator"]
            lines.append(f"- **US Deflator TVP-Regression (Kalman + RTS)**: `q_rel={tv['best_q_rel']}`, `LR={tv['lr_vs_const']}` (preferred=`{tv['time_varying_preferred']}`), RMSE OLS `{tv['rmse_ols']}` -> TVP `{tv['rmse_tvp']}`, `lag_defl`: `{tv['beta_start']['lag_defl']} -> {tv['beta_end']['lag_defl']}`.")
        if adv.get("dfm_us_gdp_nowcast"):
            dfm = adv["dfm_us_gdp_nowcast"]
            lines.append(f"- **US GDP Dynamic Factor Nowcast (DFM, real-time first-release indicators -> final vintage)**: `var_exp={dfm['factor_var_explained']}`, `AR(1)={dfm['factor_ar1']}`, OOS RMSE `{dfm['oos_rmse_dfm']}` vs mean baseline `{dfm['oos_rmse_mean_baseline']}` (`R2={dfm['oos_r2_dfm']}`).")
        if adv.get("aci_rtdsm_deflator"):
            ac = adv["aci_rtdsm_deflator"]
            lines.append(f"- **Adaptive Conformal Inference (ACI, Gibbs-Candes 2021)** on RTDSM deflator shift (`target={ac['target_coverage'] * 100:.0f}%`): static **`{ac['static_coverage'] * 100:.1f}%`** -> ACI **`{ac['aci_coverage'] * 100:.1f}%`** (`{ac['coverage_gain_pp']:+.2f} pp`, width `{ac['static_mean_width']} -> {ac['aci_mean_width']}`).")
        if adv.get("synthetic_did_it") and "att" in adv["synthetic_did_it"]:
            sd = adv["synthetic_did_it"]
            lines.append(f"- **Synthetic DiD (Inflation Targeting, balanced `1985-2012`)**: `n_treated={sd['n_treated']}`, `n_control={sd['n_control']}`, `ATT={sd['att']}` (`placebo SE={sd['se_placebo']}`, `p={sd['pvalue']}`).")
        if adv.get("honest_did_flci_it") and "bounds" in adv["honest_did_flci_it"]:
            hf = adv["honest_did_flci_it"]
            lines.append(f"- **HonestDiD FLCI (`Delta^SD(M)`, IT)**: `point={hf['point_est']}`, `se={hf['se']}`, breakdown `M*_SD={hf['breakdown_m_sd']}`.")
        if adv.get("gmm_jst_inflation") and "coef" in adv["gmm_jst_inflation"]:
            gm = adv["gmm_jst_inflation"]
            lines.append(f"- **Arellano-Bond Difference GMM (1-lag full IV, 150-yr JST inflation)**: `n={gm['n_obs']}`, `entities={gm['n_entities']}`, `iv={gm['n_instruments']}`, `coefs={dict(zip(gm['names'], gm['coef']))}`, `Hansen J={gm['hansen_j']}` (`p={gm['hansen_p']}`), `AR(1) p={gm['ar1_p']}`, `AR(2) p={gm['ar2_p']}`.")
        if adv.get("gmm_jst_inflation_collapsed") and "coef" in adv["gmm_jst_inflation_collapsed"]:
            gmc = adv["gmm_jst_inflation_collapsed"]
            lines.append(f"- **Arellano-Bond GMM (1-lag collapsed IV, Roodman 2009)**: `iv={gmc['n_instruments']}`, `coefs={dict(zip(gmc['names'], gmc['coef']))}`, `Hansen J={gmc['hansen_j']}` (`p={gmc['hansen_p']}`), `AR(1) p={gmc['ar1_p']}`, `AR(2) p={gmc['ar2_p']}`.")
        if adv.get("gmm_jst_inflation_ar2") and "coef" in adv["gmm_jst_inflation_ar2"]:
            gm2 = adv["gmm_jst_inflation_ar2"]
            lines.append(f"- **Arellano-Bond GMM (2-lag collapsed IV)**: `iv={gm2['n_instruments']}`, `coefs={dict(zip(gm2['names'], gm2['coef']))}`, `Hansen J={gm2['hansen_j']}` (`p={gm2['hansen_p']}`), `AR(1) p={gm2['ar1_p']}`, `AR(2) p={gm2['ar2_p']}`.")
        if adv.get("lucasbench_v2") and adv["lucasbench_v2"].get("summary"):
            lb2 = adv["lucasbench_v2"]
            lines += [
                "",
                f"### LucasBench v2 Full Leaderboard ({lb2['n_worlds']} worlds, 7 shift families)",
                "",
                "| Model | Mean OOD RMSE | Median RMSE | Mean R2 | Median R2 | Skill (clip) |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
            for r in lb2["summary"]:
                lines.append(
                    f"| `{r['model']}` | {r['mean_holdout_rmse']:.4f} | {r['median_holdout_rmse']:.4f} | "
                    f"{r['mean_holdout_r2']:+.4f} | {r['median_holdout_r2']:+.4f} | {r['clipped_skill']:+.4f} |"
                )
        if adv.get("dml_jst_credit_growth"):
            dm = adv["dml_jst_credit_growth"]
            lines.append(f"- **DML + Linear CATE (150-yr credit growth -> fwd GDP)**: `ATE={dm['ate']}` (`se={dm['se']}`, `p={dm['pvalue']}`), debt/GDP moderator interaction `{dm.get('cate_interaction_std')}` (`p={dm.get('cate_interaction_p')}`).")
        if adv.get("pcmci_india"):
            pc = adv["pcmci_india"]
            inv_edges = [f"{e['source']}(t-{e['lag']})->{e['target']}" for e in pc["edges"] if e["invariant"]][:6]
            lines.append(f"- **PCMCI Invariant Lagged Graph (India monthly)**: `{len(pc['edges'])}` edges (`{len(inv_edges)}` invariant >=60%: {', '.join(inv_edges) or 'none'}).")
        if adv.get("sindy_india"):
            lines.append("- **SINDy Difference Equations (India monthly)**: " + "; ".join(f"`{eq['lhs']} = {eq['expression']}`" for eq in adv["sindy_india"]["equations"]) + ".")

    lines += [
        "",
        "## Reproducibility",
        "",
        "```bash",
        "constance validate-laws --laws-dir laws --data-dir data",
        "constance atlas --include-all --laws-dir laws --data-dir data --out docs/index.html --json-out docs/results.json",
        "constance report --results docs/results.json --out docs/RESEARCH_BRIEF.md",
        "python experiments/reproduce_report.py",
        "```",
        "",
    ]

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(lines), encoding="utf-8")
    return dest
