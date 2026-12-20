# Changelog

## 2.1.0 (2026-12-19)

Empirical gap-closing and Atlas UX/coverage release (`156` laws across `20` datasets / `179,659` rows):

- **Empirical upgrades (closing every gap flagged in `v2.0.0`):**
  - **18-task Adaptive Conformal Inference (`bench.py`, `atlas.py`, `report.py`):** integrated Gibbs–Candès (2021) online ACI across all 18 real OOD tasks and all 8 models. Macro 90% coverage jumps from **`83.6% → 89.8%` (`+6.20 pp`)** for `pooled_ols` and **`78.9% → 89.9%` (`+11.01 pp`)** for `hist_gbm` — every single model reaches `89.8%–89.9%` against the `90.0%` target.
  - **`LucasBench v2` full 42-world × 9-model leaderboard (`lucasbench_v2.py`):** scored all 9 core baselines across all 42 worlds (7 shift families) with per-family breakdowns and a row-normalized RMSE heatmap (`pooled_ols` `1.3930` / `skill=+0.4387`, `ridge` `1.3948`, `autolaw` `1.3992`, `group_dro` `1.4306`, `anchor_cv` `1.4638`, `fixed_effects` `1.4820`, `hist_gbm` `1.7479`, `irm_linear` `2.1030`, `icp_ols` `3.1765`). Added second reference submission `submissions/example_anchor.py` (`1.3789` at `n_per_env=40`).
  - **Pooled 17-economy Panel Proxy-SVAR (`svar.py`):** added `svar_proxy_panel` with within-entity fixed effects and **Anderson–Rubin weak-IV-robust 95% CIs**, lifting `JSTtrilemmaIV` first-stage power from US-only **`n=41, F=3.05 (weak_iv=True)`** to **`n=1,923, F=260.79 (p=0.0, weak_iv=False)`** (`AR95 inflation=[0.4395, 1.1195]`, `gdp_growth=[0.8255, 1.4655]`).
  - **Arellano–Bond GMM collapsing & 2-lag check (`panel_causal.py`):** added `collapse=True` (Roodman 2009). On 150-year JST inflation, collapsing 9 → 3 IVs resolves `Hansen J` at 5% (`p: 0.036 → 0.077`), and a 2-lag collapsed spec lifts `AR(2)` p-value **`0.00064 → 0.0356`**.
  - **New dataset #20 — US Treasury daily par yield curve (`data.py`, `manifest.py`, `cli.py`):** `ust_yield_curve.csv` (`5,245` trading days, `2006-01-03` to `2026-12-18`, `1M–30Y` + `2s10s`, `3m10y`, butterfly curvature, regime/era flags). Added 6 cited Treasury YAML laws (`150 → 156`: `68 conditional`, `49 fragile`, `37 spurious`, `2 unidentified`; `110/156` reject homogeneity at BH FDR < 5%; `ust_slope_persistence` ranks **#3 overall at `0.79`**).
- **Atlas v2.1 UX, API polish, warning fix & test coverage:**
  - Added 4 new pure-SVG diagnostic plots in `atlas.py`: DFM actual-vs-nowcast, Synthetic DiD treated-vs-control fit, 18-task Static-vs-ACI dumbbell chart, and 42-world × 9-model `LucasBench v2` RMSE heatmap, plus Panel Proxy-SVAR IRFs and `api/v1/laws/{id}.json` links on every law card.
  - Added `docs/api/v1/lucasbench_v2.json` endpoint and `score` alias field in `static_api.py`, plus non-blocking progressive `fetch("api/v1/index.json")` status probe on `http(s):` origins (retaining 100% offline/sandbox inline fallback).
  - Eliminated the `scipy` catastrophic-cancellation `RuntimeWarning` in `invariance.py` (`icp`) using a guarded direct Welch t-test on near-constant residual slices.
  - Added `tests/test_v21.py` (offline `data.py` parser/mocked-fetch tests, all 19 `atlas.py` SVG XML-validity checks, `svar_proxy_panel`, GMM collapse, `run_lucasbench_v2_leaderboard`, and `example_anchor.py`).

## 2.0.0 (2026-12-19)

Phases 1–3 expansion across data scale, flagship macroeconometrics, open benchmarking, registry expansion, and static JSON API (**zero paid backends, CPU-only, keyless**).

- **Phase 1 — Scale & Data (`15 -> 19` datasets, `174,414` rows, `29.53 MB`):**
  - Added `manifest.py` (`build_manifest`, `verify_manifest`, optional Parquet snapshot export) generating SHA-256 checksums, row/column counts, and provenance metadata in `data/manifest.json`.
  - Added 4 official keyless datasets in `data.py`:
    - `jst_macrohistory.csv` (`2,718` rows, `1870–2020`, `18` economies, Jordà-Schularick-Taylor Macrohistory R6 `.xlsx`, including `JSTtrilemmaIV`).
    - `bis_property_prices.csv` (`8,953` rows, `61` areas, BIS SDMX v2 `WS_SPP`).
    - `bis_total_credit.csv` (`9,147` rows, `48` areas, BIS SDMX v2 `WS_TC` 2.0).
    - `wb_commodities_monthly.csv` (`780` rows, `1960M01–2024M12`, World Bank Pink Sheet).
  - Added `.zenodo.json` citation deposit metadata.
- **Phase 2 — Flagship Econometrics (`37` source modules):**
  - `svar.py`: Cholesky SVAR with residual bootstrap bands & FEVD (`svar_cholesky`), Uhlig/RWZ Haar-QR sign-restricted SVAR (`svar_sign_restricted`), external-instrument Proxy-SVAR (`svar_proxy`, first-stage F + weak-IV warning), and Minnesota-prior Bayesian VAR (`bvar_minnesota`).
  - `statespace.py`: Time-varying parameter regression (`tvp_regression`, Kalman filter + RTS smoother with marginal-likelihood drift selection using identical `P0`/`b0` prior for constant `q=0` vs TVP) and missing-data-tolerant EM-PCA Dynamic Factor Model nowcasting (`dynamic_factor_nowcast`).
  - `panel_causal.py`: Synthetic DiD (`synthetic_did`, Arkhangelsky et al. 2021), Rambachan-Roth smoothness `Delta^SD(M)` FLCI bounds (`honest_did_flci`), Arellano-Bond Difference GMM (`system_gmm_ab`, Hansen J + AR(1)/AR(2)), and Double/Debiased ML with linear CATE moderator (`dml_cate`).
  - `conformal.py`: Gibbs–Candès (2021) Adaptive Conformal Inference (`adaptive_conformal_intervals`).
  - `causality.py`: PCMCI-style multi-environment lagged causal discovery (`pcmci_invariant`).
  - `autolaw.py`: SINDy-style invariant difference-equation discovery (`discover_sindy_dynamics`).
  - `advanced_suite.py`: End-to-end live empirical suite (`run_advanced_econometrics_suite`) wired into `docs/results.json`, `docs/RESEARCH_BRIEF.md` (Section 14), and `docs/index.html`.
- **Phase 3 — Open Benchmark, Registry, Static API & Atlas v2:**
  - Expanded validated YAML law registry **`83 -> 150` laws** (`64 conditional`, `47 fragile`, `37 spurious`, `2 unidentified`; `105/150` reject slope homogeneity at BH FDR < 5%).
  - Expanded real-data zero-shot OOD leaderboard **`14 -> 18` tasks** (`jst_phillips_gold_to_fiat`, `jst_okun_pre_to_post_gfc`, `bis_hpp_ae_to_em`, `bis_tc_ae_to_em`).
  - Added `lucasbench_v2.py` (**42** synthetic worlds: 12 baseline + 6×5 new stress families) and `score_submission`, plus `submissions/{README.md,example_ridge.py}` and `.github/workflows/pr_validate.yml`.
  - Added `static_api.py` generating zero-backend REST-like JSON endpoints under `docs/api/v1/` (`index.json`, `laws.json`, `laws/{name}.json`, `leaderboard.json`, `lucasbench.json`, `diagnostics.json`, `cases.json`, `advanced.json`, `manifest.json`).
  - Added 7 CLI subcommands (`manifest`, `svar`, `tvp`, `aci`, `advanced`, `score-submission`, `static-api`; **28 subcommands total**) and `--include-advanced` / `--api-out` flags on `atlas`.
  - Expanded `docs/index.html` from **`13 -> 17` interactive tabs** (`SVAR & BVAR`, `TVP & DFM`, `Panel Causal`, `API & Registry`) with pure-SVG Cholesky IRF fan and RTS TVP persistence charts while preserving full offline/sandbox self-contained rendering.

## 1.2.0 (2026-12-19)

- **Critical statistical bug fixes:**
  - **Task-balanced OOD testing (`bench.py`, `atlas.py`, `report.py`):** fixed `v1.1.0` pooled-row Diebold-Mariano/conformal domination by `us_counties_pre2020_to_post` (`17,987 / 38,840 = 46.3%` rows). Leaderboard now reports equal-weight (`1/K`) paired Wilcoxon signed-rank p-values, per-task HLN DM win/tie/loss counts, and macro-averaged conformal calibration curves (`pooled_ols` 90% coverage: `83.1%` macro vs `87.0%` pooled).
  - **Monthly cron refresh (`refresh.yml`):** fixed missing `.[rtdsm]` (`openpyxl`) extra, added `constance drift` step summary, `constance report`, and `experiments/reproduce_report.py`.
- **New econometric & API modules (`30` source modules total):**
  - `structural.py`: Hodrick-Prescott filter (`hp_filter`), Hamilton (2018) regression filter (`hamilton_filter`), and 2-state Gaussian Markov regime switching (`markov_regime_switch_2state`, EM + Hamilton filter + Kim smoother).
  - `panel.py`: Pesaran (2006) heterogeneous Mean-Group CCE (`fit_ccemg`) wired alongside `CCEP` and `FE-DK` in `Spatial & CCE`, `RESEARCH_BRIEF.md`, and `constance spatial`.
  - `api.py`: compact formula API (`parse_formula`, `audit_formula`) and multi-format table exporter (`format_records`: `json`, `csv`, `md`, `latex`, `table`).
- **CLI, Atlas, and Law expansion (`67 -> 83` laws):**
  - Added 3 CLI subcommands (`constance drift`, `constance filter`, `constance formula --format ...`; **21 subcommands total**).
  - Added URL hash deep-linking (`#tab=spatial`, `#tab=revisions`, etc.), `CCEMG` column, and Markov regime table to `docs/index.html`.
  - Added 16 validated YAML law specs (`83` total: `41 conditional`, `20 fragile`, `20 spurious`, `2 unidentified`; `58/83` reject homogeneity at BH FDR < 5%).
  - Expanded AutoLaw discovery suites from `4 -> 8` (`eu_hicp_headline` `R² = 0.916`, `bis_taylor_rule` `R² = 0.826`, `bis_dsr_growth`, `owid_emissions_growth`).
  - Added **Section 13: Assumptions and Limitations** to `docs/RESEARCH_BRIEF.md` and `docs/methodology.md`.
- **CI, testing, and governance:**
  - Added `ruff check`, `mypy src/constance` (`0` errors across 30 files), and `pytest --cov=constance` to `.github/workflows/ci.yml` and configured `[tool.ruff]` / `[tool.mypy]` in `pyproject.toml`.
  - Added `tests/test_reference_parity.py` (exact normal equations/HC1, HP FOC, Hamilton OLS projection, BH/Holm exact values, CCEMG recovery, ADF power) and `tests/test_v12.py`.
  - Added `SECURITY.md`, `CODE_OF_CONDUCT.md`, and `.github/ISSUE_TEMPLATE/{bug_report,propose_law}.yml`.

## 1.1.0 (2026-12-19)

- **Full CLI, Atlas, and Brief wiring:** added 7 CLI subcommands (`spatial`, `compare-forecasts`, `did`, `synth`, `coint`, `granger`, `revisions`), expanded `docs/index.html` to **13 tabs** (new `Spatial & CCE`, `Revisions`, and `Forecast & Cal` tabs + 4 pure-SVG charts: HonestDiD sensitivity fan, Diebold-Mariano p-value heatmap, conformal calibration reliability curve, RTDSM GDP vintage timeline), updated `docs/RESEARCH_BRIEF.md` to 12 sections, and exported 11 standalone SVGs.
- **Econometric rigor upgrades:**
  - `panel.py`: exact Pesaran (2006) Common Correlated Effects Pooled (`fit_cce`) via entity-specific leave-one-out factor proxy projection with Driscoll-Kraay SEs.
  - `did.py`: `sun_abraham` (2021) interaction-weighted staggered DID estimator and `honest_did_bounds` (Rambachan-Roth 2023 relative-magnitude sensitivity bounds returning exact breakdown `M*`).
  - `invariance.py`: `icp_robust` (two-sample Kolmogorov-Smirnov + moving-block bootstrap residual invariance for dependent macro residuals).
- **Real-time macro revision auditing (`revisions.py`) & 3 new keyless datasets (15 total):**
  - `rtdsm_vintages.csv` — Philadelphia Fed RTDSM quarterly US real GDP, deflator, and consumption (`1966:Q1–2026:Q3`, `243` quarters, first-release vs 1-year-revised vs `2026Q4` final vintage).
  - `bis_dsr.csv` — BIS quarterly Debt Service Ratios (`WS_DSR`, Private/Household/NFC, `3,508` rows).
  - `eu_hicp.csv` — Eurostat annual HICP inflation decomposition (`prc_hicp_aind`, `999` rows, headline/food/energy/core).
  - Added `revision_summary` (Mankiw-Shapiro news vs noise), `revision_audit` (HAC slope drift + sign flip), and `compare_snapshots` (cron drift detection).
- **Expanded law library (`40 -> 67` validated YAML specs):** +27 new specs across `world_panel`, `bis_dsr`, `eu_hicp`, `rtdsm_vintages`, `bis_credit_gap`, `owid_co2_panel`, `india_monthly`, and `india_states`.
- **Benchmark rigor (`bench.py`):** expanded real-data OOD leaderboard from `10 -> 14` tasks (adding adversarial `phillips_tail_surge`, `credit_crisis_shock`, plus `bis_dsr_ae_to_em` and `eu_hicp_core_to_cee`), added pairwise HLN Diebold-Mariano p-value matrix, paired bootstrap 95% CIs vs OLS, conformal calibration curves (`50%–95%`), and `median_holdout_r2` + clipped skill score on `LucasBench`.
- Added optional extra `rtdsm = ["openpyxl>=3.1"]` and `tests/test_v11.py` (`65` tests passing, zero warnings).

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
