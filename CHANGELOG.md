# Changelog

## 1.0.0 (2026-12-19)

- First stable release (`Development Status :: 5 - Production/Stable`).
- Added PEP 561 `py.typed` marker (bundled via `package-data`), `python -m constance` entrypoint (`__main__.py`), and `constance --version`.
- Added PyPI/packaging metadata (`[project.urls]`, classifiers) and `tests/test_packaging.py`.
- Updated `README.md` and `docs/methodology.md` for all 40 laws, 12 datasets, 26 modules, and `0.8.0`/`0.9.0` findings (spatial CD, Diebold-Mariano, conformal calibration, research brief, and automated GitHub Releases).
- Verified isolated virtual environment wheel installation and full CLI smoke suite.

## 0.9.0 (2026-12-19)

- Added `spatial.py` (`pesaran_cd_test`, `collinearity_diagnostics`, `build_group_leaveout_mean`).
- Added `forecast.py` (Harvey-Leybourne-Newbold `diebold_mariano_test` and `conformal_calibration_curve`).
- Added 5 YAML law specs (`female_lfpr_income`, `fx_reserves_inflation`, `india_iip_decomp`, `india_fuel_food_cpi`, `us_county_pop_growth`; 40 total).
- Added `.github/workflows/release.yml` to automatically build wheels/sdists and publish GitHub Releases with attached artifacts on every `v*` tag.

## 0.8.0 (2026-12-19)

- Added `report.py` and CLI commands `constance report` and `constance case-studies`.
- Generated self-contained `docs/RESEARCH_BRIEF.md` from `docs/results.json`.

## 0.7.0 (2026-12-19)

- Added `synth.py` (Abadie-Diamond-Hainmueller synthetic control with SLSQP simplex weights and in-space placebo RMSPE ratios).
- Added `coint.py` (`adf_test` unit-root test and `engle_granger_coint` residual cointegration check).
- Added `causality.py` (BIC-selected `granger_test`, `granger_network`, and Fisher-z `invariant_pc_skeleton`).
- Added `case_studies.py` with live empirical studies: Inflation Targeting staggered DID (32 IMF adopters), Synthetic India 2015 FIT, India monthly Granger network, global invariant PC skeleton, and Engle-Granger cointegration checks on level laws.
- Added 10th atlas tab (`Case Studies`) with event-study and synthetic-control SVGs plus standalone `it_event_study.svg` and `synth_india_fit.svg` figures.

## 0.6.0 (2026-12-19)

- Added 5 keyless datasets (`bis_credit_gap`, `bis_long_cpi`, `bis_eer_panel`, `owid_co2_panel`, `us_county_income`) and 8 World Bank indicators (12 datasets, 148,063 rows total).
- Expanded law library from 19 to 35 validated YAML specs covering monetary rules, credit booms, exchange-rate passthrough, 55-year inflation persistence, Environmental Kuznets Curve, 57-year US county convergence, development curves, and Indian CPI/GSDP/rebase panels.
- Expanded `LucasBench` Track A to 12 synthetic worlds across 9 estimators (adding `irm_linear` and `group_dro`) and Track C to 10 real-data zero-shot OOD transfer tasks across 8 estimators.
- Added `run_real_diagnostics_suite` (Jorda Local Projections IRFs, state-dependent AE vs EM ERPT, Bai-Perron multi-break timelines, quantile tail-invariance profiles, specification curves, and BH/Holm multiple-testing corrections).
- Upgraded single-file interactive atlas (`docs/index.html`) to 9 tabs with IRF fan SVGs, quantile curves, specification curves, theme toggle, and client-side CSV/JSON export.
- Added `CITATION.cff`, `examples/quickstart.py`, and standalone SVG figure exports in `experiments/reproduce_report.py`.

## 0.4.0 (2026-12-19)

- Added `did.py` (two-way FE event study and Callaway-Sant'Anna staggered ATT).
- Added `regimes.py` (Bai-Perron DP multi-break detection, Jorda local projections, state-dependent LP).
- Added `quantile.py` (HiGHS LP quantile regression and tail-invariance profiles).
- Added `robustness.py` (Benjamini-Hochberg FDR, Holm-Bonferroni, jackknife sensitivity, specification curve).
- Added `invariant_ml.py` (linear IRMv1 and Group DRO).

## 0.3.0 (2026-12-19)

- Added `panel.py`, `nonlinear_icp`, `select_anchor_gamma`, `bis_policy_rates`, `india_monthly`, AutoLaw hinge/time/unit/bootstrap upgrades, `validate-laws`, and real-data OOD leaderboard.

## 0.2.0 (2026-12-19)

- Added `phase.py`, `counterfactual.py`, `us_counties`, `eu_nuts3`, and `india_rebase_gva` (11 laws).

## 0.1.0 (2026-12-19)

- Initial release with OLS/HAC, Chow/Sup-Wald, ICP, Anchor Regression, conformal intervals, AutoLaw, 6 synthetic worlds, `world_panel`, `india_states`, CLI, and static atlas.
