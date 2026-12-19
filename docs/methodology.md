# Methodology

`constance` evaluates whether a macroeconomic regression relationship stays stable across regimes (time periods, income groups, monetary regimes, sub-national zones, or statistical base years) using public keyless datasets and CPU-only statistical tests.

## Estimators and diagnostics (`src/constance/`)

- **OLS and HAC covariance (`ols.py`)**: SVD/QR least squares with `ols`, `hc1`, `hc3`, and Newey-West `hac` covariance matrices.
- **Structural breaks (`ols.py`, `regimes.py`)**: Fixed-date `chow_test`, unknown-break `sup_wald_test`, and dynamic-programming multi-break `bai_perron_breaks` (up to `m=3`) with BIC model selection.
- **Panel fixed effects, CCE, and IV (`panel.py`)**: One-way and two-way fixed effects with `hc1`, entity, time, Cameron-Gelbach-Miller two-way clustered, and Driscoll-Kraay SEs; Pesaran (2006) Common Correlated Effects (`fit_cce`) with entity-specific leave-one-out factor proxy projection; Rademacher/Webb `wild_cluster_bootstrap`; `fit_2sls` with first-stage F and weak-IV check.
- **Spatial dependence and collinearity (`spatial.py`)**: Pesaran cross-sectional dependence test (`pesaran_cd_test`), predictor VIF / condition-number diagnostics (`collinearity_diagnostics`), and leave-one-out peer means (`build_group_leaveout_mean`).
- **Difference-in-differences and sensitivity (`did.py`)**: Two-way FE `event_study` (with joint pre-trend Wald test), staggered `callaway_santanna` group-time `ATT(g, t)`, `sun_abraham` (2021) interaction-weighted estimator, and Rambachan-Roth (2023) `honest_did_bounds` with exact breakdown `M*`.
- **Real-time macro revisions (`revisions.py`)**: First-release vs final-vintage `revision_summary` (bias, MAE/RMSE, AC1, sign flips, Mankiw-Shapiro news vs noise), HAC `revision_audit` for regression slope drift, and `compare_snapshots` drift detection.
- **Synthetic control (`synth.py`)**: Abadie-Diamond-Hainmueller convex donor weights via SLSQP with in-space placebo RMSPE ratios (`synthetic_control`).
- **Cointegration (`coint.py`)**: Augmented Dickey-Fuller unit-root test (`adf_test`) and residual-based Engle-Granger cointegration test (`engle_granger_coint`).
- **Temporal and causal structure (`causality.py`)**: BIC-selected `granger_test`, pairwise `granger_network`, and Fisher-z `invariant_pc_skeleton` across environments.
- **Local projections (`regimes.py`)**: Jorda (2005) `local_projections` and binary `state_dependent_lp` with Newey-West HAC SEs and per-horizon Wald difference p-values.
- **Quantile tail invariance (`quantile.py`)**: Exact linear-programming quantile regression via HiGHS (`fit_quantile`) and cross-environment tail dispersion (`quantile_invariance_profile`, `tail_instability_ratio`).
- **Multiple testing and robustness (`robustness.py`)**: `benjamini_hochberg` FDR, `holm_bonferroni` FWER, `jackknife_env_sensitivity`, and `spec_curve` across control subsets, FE choices, winsorization levels, and sample windows.
- **Invariant ML baselines (`invariant_ml.py`)**: Linear IRMv1 (`fit_irm_linear`) and Group DRO (`fit_group_dro_linear`) for OOD transfer comparison.
- **ICP and Anchor Regression (`invariance.py`)**: Residual-invariance subset search (`icp`, `nonlinear_icp`, and dependence-robust KS + block-bootstrap `icp_robust`) and `anchor_regression` with leave-one-environment-out `select_anchor_gamma`.
- **Conformal intervals and forecast tests (`conformal.py`, `forecast.py`)**: Split conformal and environment-weighted conformal intervals calibrated strictly on non-holdout observations, empirical coverage curves (`conformal_calibration_curve`), and Harvey-Leybourne-Newbold finite-sample `diebold_mariano_test`.
- **AutoLaw (`autolaw.py`)**: Sparse/beam equation search with interactions, ratios, signed logs, lags/differences (`add_time_transforms`), training-only quantile hinges, unit-tag checks, and environment-stratified bootstrap selection frequencies.
- **Phase diagrams and counterfactuals (`phase.py`, `counterfactual.py`)**: Rolling slopes, regime-binned stability diagrams, and pooled-vs-anchor counterfactual shock simulation.
- **Case studies, benchmarks, and reporting (`case_studies.py`, `bench.py`, `report.py`, `atlas.py`)**: Live empirical policy audits, 12-world synthetic `LucasBench`, 10-task real-data OOD leaderboard, Markdown research brief generator (`docs/RESEARCH_BRIEF.md`), and zero-dependency single-file HTML atlas (`docs/index.html`).

## Keyless data sources (`data/`, 15 datasets)

| Dataset | Rows | Official source |
| --- | ---: | --- |
| `world_panel.csv` | 12,544 | World Bank Open Data bulk CSV ZIP (25 indicators, 217 economies) |
| `us_counties.csv` | 43,590 | US BEA `CAGDP1.zip` real county GDP |
| `us_county_income.csv` | 37,319 | US BEA `CAINC1.zip` county personal income and population (1970–2025, 5-yr waves) |
| `eu_nuts3.csv` | 16,598 | Eurostat `nama_10r_3gdp` NUTS-3 regional GDP |
| `owid_co2_panel.csv` | 14,718 | Our World in Data `owid-co2-data.csv` (223 countries, 1960–2025) |
| `bis_long_cpi.csv` | 9,759 | BIS SDMX v2 `WS_LONG_CPI` monthly CPI (15 economies, 1970–2025) |
| `bis_eer_panel.csv` | 5,907 | BIS SDMX v2 `WS_EER` nominal broad EER joined with `WS_LONG_CPI` |
| `bis_credit_gap.csv` | 5,820 | BIS SDMX v2 `WS_CREDIT_GAP` quarterly credit-to-GDP gap + WB growth/inflation |
| `bis_dsr.csv` | 3,508 | BIS SDMX v2 `WS_DSR` quarterly private/household/NFC debt-service ratios + WB macro |
| `bis_policy_rates.csv` | 1,076 | BIS SDMX v2 `WS_CBPOL` policy rates + WB inflation/GDP (41 central banks) |
| `eu_hicp.csv` | 999 | Eurostat `prc_hicp_aind` annual HICP headline, food, energy, and core |
| `india_states.csv` | 420 | MoSPI eSankhyiki NAS state GSDP + NASA POWER weather anomalies |
| `rtdsm_vintages.csv` | 243 | Philadelphia Fed RTDSM (`ROUTPUT`, `P`, `RCON`), `1966:Q1–2026:Q3` first release vs `2026Q4` final |
| `india_rebase_gva.csv` | 159 | MoSPI eSankhyiki NAS `2011-12` vs `2022-23` base-year sectoral GVA |
| `india_monthly.csv` | 156 | MoSPI eSankhyiki CPI (`2012=100`), IIP (`2011-12=100`), BIS `M.IN` repo rate (`2013–2025`) |
