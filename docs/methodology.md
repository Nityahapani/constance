# Methodology

`constance` evaluates whether a macroeconomic regression relationship stays stable across regimes (time periods, income groups, monetary policy regimes, sub-national zones, or statistical base years) using keyless public datasets and CPU-only statistical tests.

## Estimators

- **OLS and HAC covariance (`ols.py`)**: SVD/QR least squares with `ols`, `hc1`, `hc3`, and Newey-West `hac` covariance matrices.
- **Structural break tests (`ols.py`)**: Fixed-date `chow_test` and unknown-break `sup_wald_test` with Hansen-style trimming (default 15% from each edge) and Bonferroni-bounded max-F p-values.
- **Panel fixed effects (`panel.py`)**: One-way (entity) and two-way (entity + time, alternating projections) fixed effects with `hc1`, entity-clustered, time-clustered, Cameron-Gelbach-Miller two-way clustered, and Driscoll-Kraay covariance estimators.
- **Wild cluster bootstrap (`panel.py`)**: Rademacher/Webb-weight bootstrap p-values for panels with small cluster counts (e.g. Indian zones or base-year regimes).
- **Two-stage least squares (`panel.py`)**: `fit_2sls` with homoskedastic/HC1 covariance, first-stage F-statistic, and Stock-Yogo 10% maximal size rule-of-thumb weak-instrument flag.
- **Invariant Causal Prediction (`invariance.py`)**: Enumerates predictor subsets and tests equality of residual distributions across environments using pooled-vs-environment F and Levene tests (optionally demeaning residuals within each environment). `nonlinear_icp` expands candidate predictors with polynomial terms of degree `d` before running the same invariance check.
- **Anchor Regression (`invariance.py`)**: Minimizes `(1 - gamma) ||(I - P_A)(y - Xb)||^2 + gamma ||P_A(y - Xb)||^2` across `gamma >= 0` (`gamma = 0`: fixed effects, `gamma = 1`: OLS, `gamma -> inf`: TSLS). `select_anchor_gamma` chooses `gamma` by leave-one-environment-out worst-case RMSE over a logarithmic grid.
- **Conformal intervals (`conformal.py`)**: Split conformal and environment-weighted conformal intervals (`env_weighted_conformal_interval`) calibrated strictly on non-holdout observations.
- **AutoLaw (`autolaw.py`)**: Builds sparse/beam candidate sets over raw predictors, pairwise interactions, ratios, signed logs, optional lags/differences (`add_time_transforms`), and training-only quantile hinges (`include_hinges`). Scores candidates by worst-environment RMSE under leave-one-environment-out validation, checks scale/dimension consistency (`check_unit_tags`), and reports environment-stratified bootstrap selection frequencies.

## Autonomy Score and Verdicts

Each law audit combines:
1. Leave-one-environment-out $R^2$ (`loeo_r2_mean`),
2. Slope heterogeneity Wald p-value (`heterogeneity_p`),
3. Cross-environment sign consistency,
4. Unknown-date `sup_wald_test` break stability,
5. Anchor-regression sign stability across `gamma in [0, 1, 2, 5, 10, 25, 50, 100]`,
6. ICP set status (`identified`, `ambiguous`, `rejected`).

Verdicts:
- `unidentified`: cross-environment shift is too weak or ICP returns `ambiguous` with high predictive stability (abstains rather than claiming invariance).
- `invariant`: score >= 0.72, no strong slope heterogeneity or sign flip.
- `conditional`: score >= 0.45 with meaningful transfer (`loeo_r2_mean > 0` or ICP identified) while shifting in magnitude or timing across regimes.
- `fragile`: score in `[0.25, 0.45)` or severe slope shift across regimes.
- `spurious`: poor leave-one-environment-out transfer or sign flip under Anchor regularization.

## Keyless Data Sources

| Dataset | Rows | Official source |
| --- | ---: | --- |
| `world_panel.csv` | 12,544 | World Bank Open Data bulk CSV ZIP (17 indicators, 217 economies) |
| `bis_policy_rates.csv` | 1,076 | BIS SDMX v2 `WS_CBPOL` joined with WB inflation and GDP (41 central banks) |
| `india_monthly.csv` | 156 | MoSPI eSankhyiki CPI (`2012=100`), IIP (`2011-12=100`), BIS `M.IN` repo rate (`2013-01` to `2025-12`) |
| `india_states.csv` | 420 | MoSPI eSankhyiki NAS state GSDP + NASA POWER monthly rainfall/temperature anomalies |
| `india_rebase_gva.csv` | 159 | MoSPI eSankhyiki NAS `2011-12` vs `2022-23` base-year sectoral GVA |
| `us_counties.csv` | 43,590 | US BEA `CAGDP1.zip` real county GDP |
| `eu_nuts3.csv` | 16,598 | Eurostat `nama_10r_3gdp` NUTS-3 regional GDP |

All endpoints are public and require no API keys or account registration.
