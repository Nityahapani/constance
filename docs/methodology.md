# Methodology

`constance` evaluates whether a macroeconomic regression relationship stays stable across regimes (time periods, income groups, monetary regimes, sub-national zones, or statistical base years) using public keyless datasets and CPU-only statistical tests.

## Estimators and diagnostics

- **OLS and HAC covariance (`ols.py`)**: SVD/QR least squares with `ols`, `hc1`, `hc3`, and Newey-West `hac` covariance matrices.
- **Structural breaks (`ols.py`, `regimes.py`)**: Fixed-date `chow_test`, unknown-break `sup_wald_test`, and dynamic-programming multi-break `bai_perron_breaks` (up to `m=3`) with BIC model selection.
- **Panel fixed effects and IV (`panel.py`)**: One-way and two-way fixed effects with `hc1`, entity, time, Cameron-Gelbach-Miller two-way clustered, and Driscoll-Kraay SEs; Rademacher/Webb `wild_cluster_bootstrap`; `fit_2sls` with first-stage F and weak-IV check.
- **Difference-in-differences (`did.py`)**: Two-way FE `event_study` (with joint pre-trend Wald test) and staggered `callaway_santanna` group-time `ATT(g, t)` with unit-bootstrap SEs.
- **Local projections (`regimes.py`)**: Jorda (2005) `local_projections` and binary `state_dependent_lp` with Newey-West HAC SEs and per-horizon Wald difference p-values.
- **Quantile tail invariance (`quantile.py`)**: Exact linear-programming quantile regression via HiGHS (`fit_quantile`) and cross-environment tail dispersion (`quantile_invariance_profile`, `tail_instability_ratio`).
- **Multiple testing and robustness (`robustness.py`)**: `benjamini_hochberg` FDR, `holm_bonferroni` FWER, `jackknife_env_sensitivity`, and `spec_curve` across control subsets, FE choices, winsorization levels, and sample windows.
- **Invariant ML baselines (`invariant_ml.py`)**: Linear IRMv1 (`fit_irm_linear`) and Group DRO (`fit_group_dro_linear`) for OOD transfer comparison.
- **ICP and Anchor Regression (`invariance.py`)**: Residual-invariance subset search (`icp`, `nonlinear_icp`) and `anchor_regression` with leave-one-environment-out `select_anchor_gamma`.
- **Conformal intervals (`conformal.py`)**: Split conformal and environment-weighted conformal intervals calibrated strictly on non-holdout observations.
- **AutoLaw (`autolaw.py`)**: Sparse/beam equation search with interactions, ratios, signed logs, lags/differences (`add_time_transforms`), training-only quantile hinges, unit-tag checks, and environment-stratified bootstrap selection frequencies.

## Keyless data sources (`data/`, 23 MB total)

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
| `bis_policy_rates.csv` | 1,076 | BIS SDMX v2 `WS_CBPOL` policy rates + WB inflation/GDP (41 central banks) |
| `india_states.csv` | 420 | MoSPI eSankhyiki NAS state GSDP + NASA POWER weather anomalies |
| `india_rebase_gva.csv` | 159 | MoSPI eSankhyiki NAS `2011-12` vs `2022-23` base-year sectoral GVA |
| `india_monthly.csv` | 156 | MoSPI eSankhyiki CPI (`2012=100`), IIP (`2011-12=100`), BIS `M.IN` repo rate (`2013–2025`) |
