# Empirical Invariance of Macroeconomic Relationships

*Auto-generated from `docs/results.json` by `constance report`.*

## 1. Summary

This brief audits **156 macroeconomic relationships** across **20 official keyless datasets** (World Bank, BIS, Philadelphia Fed RTDSM, US Treasury, JST Macrohistory, US BEA, Eurostat, MoSPI eSankhyiki, NASA POWER, and Our World in Data).

- Verdict distribution: `conditional`: 68, `fragile`: 49, `spurious`: 37, `unidentified`: 2.
- Multiple testing (Benjamini-Hochberg on slope heterogeneity): **110 / 156** reject homogeneity at FDR < 5%.
- Sign flips between pooled OLS and Anchor regression (`gamma=5`): **3** (`india_phillips_monthly`, `india_rebase_gva`, `trade_growth`).

## 2. Highest- and Lowest-Scoring Relationships

| Law | Dataset | Verdict | Score | n | LOEO R2 | Sup-Wald Break | ICP |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `india_taylor_rule` | `india_monthly` | conditional | 0.86 | 142 | +0.934 | 2022.33 | identified |
| `bis_dsr_persistence` | `bis_dsr` | conditional | 0.80 | 3380 | +1.000 | 2020 | identified |
| `ust_slope_persistence` | `ust_yield_curve` | conditional | 0.79 | 5244 | +0.994 | 2014.00 | rejected |
| `bis_tc_persistence` | `bis_total_credit` | conditional | 0.75 | 2225 | +0.982 | 2016.75 | rejected |
| `eu_hicp_food_to_core` | `eu_hicp` | conditional | 0.75 | 853 | +0.527 | 2022 | rejected |
| `eu_hicp_persistence` | `eu_hicp` | conditional | 0.75 | 961 | +0.543 | 2021 | rejected |
| `taylor_rule_eras` | `bis_policy_rates` | conditional | 0.75 | 919 | +0.841 | 2008 | rejected |
| `wb_cmd_precious_persist` | `wb_commodities_monthly` | conditional | 0.75 | 767 | +0.862 | 1980.08 | rejected |
| `wb_cmd_total_persist` | `wb_commodities_monthly` | conditional | 0.75 | 767 | +0.894 | 1974.08 | rejected |
| `wb_cmd_energy_metals` | `wb_commodities_monthly` | conditional | 0.72 | 767 | +0.899 | 1988.50 | rejected |
| `bis_policy_real_rate_growth` | `bis_policy_rates` | spurious | 0.05 | 954 | -0.159 | 2008 | rejected |
| `wagner_law` | `world_panel` | spurious | 0.01 | 7814 | +0.018 | 2019 | rejected |
| `bis_tc_real_rate` | `bis_total_credit` | spurious | 0.01 | 851 | -0.013 | 2018.75 | rejected |
| `co2_intensity_income` | `owid_co2_panel` | spurious | 0.00 | 9800 | -0.398 | 2002 | rejected |
| `us_county_convergence` | `us_counties` | spurious | 0.00 | 35946 | -0.004 | 2021 | rejected |

## 3. Multi-Break Timelines (Bai-Perron, BIC-selected)

| Series | n | Breaks | Dates |
| --- | ---: | ---: | --- |
| India RBI repo rule (monthly, 2013-2025) | 143 | 2 | 2020.17, 2022.33 |
| US CPI persistence (1970-2025) | 666 | 1 | 1980.58 |
| India CPI persistence (1970-2025) | 663 | 0 | none |
| Global Taylor rule (41 central banks, annual) | 919 | 2 | 2007, 2021 |

### Two-State Gaussian Markov Regimes

| Series | Low Mean (SD) | High Mean (SD) | Exp. Dur. (Low/High) | High Share | BIC |
| --- | --- | --- | --- | ---: | ---: |
| US GDP deflator QoQ (1966-2026) | +2.31 (1.07) | +6.59 (2.21) | 72.3 / 31.4 | 28.0% | 886.5 |
| India headline CPI YoY (2013-2025) | +2.80 (0.95) | +5.76 (1.40) | 17.3 / 34.3 | 73.8% | 539.8 |

## 4. Dynamic Responses (Jorda Local Projections)

- **Global inflation response to +1pp excess money growth (years)**: `h=0` = `+0.0916` (`p=0.0000`), `h=1` = `+0.1241` (`p=0.0000`).
- **India headline CPI response to +1pp RBI repo change (months)**: `h=0` = `+0.1934` (`p=0.6019`), `h=1` = `+0.5231` (`p=0.3485`).
- **India headline CPI response to +1pp food inflation (months)**: `h=0` = `+0.4220` (`p=0.0000`), `h=1` = `+0.3817` (`p=0.0000`).
- **CPI response to +1pp NEER depreciation: AE vs EM (months)**: at horizon `h=3`, AE = `+0.0101` vs EM = `+0.0764` (`diff p = 0.000001`).

## 5. Tail vs Median Stability (Quantile Invariance)

| Relationship | Environments | Tail Instability Ratio | Warning (>=2.0) |
| --- | ---: | ---: | --- |
| `india_food_passthrough` | 2 | 4.08 | yes |
| `okun_law` | 4 | 1.97 | no |
| `phillips_curve` | 3 | 1.64 | no |
| `credit_gap_ae_em` | 2 | 4.72 | yes |

## 6. Specification Curve Summaries

| Law | Specs | Median Coef | IQR | Same Sign | p < 0.05 |
| --- | ---: | ---: | --- | ---: | ---: |
| `india_taylor_rule` | 48 | +0.0215 | [-0.0963, 0.0337] | 62% | 62% |
| `phillips_curve` | 72 | -0.0044 | [-0.0084, -0.0012] | 81% | 0% |
| `okun_law` | 48 | -0.0762 | [-0.0818, -0.0714] | 100% | 81% |
| `debt_growth` | 72 | -0.0007 | [-0.0052, 0.0028] | 50% | 14% |
| `trade_growth` | 72 | +0.0052 | [0.0027, 0.0078] | 94% | 61% |

## 7. Policy Case Studies, HonestDiD, and Cointegration

- **Inflation targeting staggered DID**: `n=6282`, `units=166`, Callaway-Sant'Anna `ATT = -0.93538` (`se=0.15444`, `p=0.0`), Sun-Abraham IW `ATT = -0.86978` (`se=0.26025`, `p=0.000832`), event-study `pretrend_p = 1.8e-05`, HonestDiD breakdown **`M* = 0.0`**.
- **Synthetic India (2015 FIT)**: `donors=95`, `pre_rmspe=1.93754`, `post_rmspe=1.08188`, `post_mean_gap=-0.12377`, `placebo_p=1.0`.
- **India monthly Granger network**: `repo_rate -> cpi_misc_infl` (p=0.0005); `cpi_misc_infl -> repo_rate` (p=0.0022); `cpi_general_infl -> repo_rate` (p=0.0050); `iip_general_growth -> cpi_misc_infl` (p=0.0079).
- **Cointegration (5% Engle-Granger)**: passed = ['us_cpi_persistence', 'in_cpi_persistence']; failed = ['india_cpi_food', 'india_repo_cpi', 'ekc_ind', 'ekc_usa', 'ekc_chn'].

## 8. Cross-Sectional Dependence (Pesaran CD), VIF, and CCEP / CCEMG vs FE

| Law | Focus | CD Stat | avg |rho| | CD 5% | max VIF | FE (DK SE) | CCEP (DK SE) | CCEMG (SE) | CCEP Shift |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `phillips_curve` | `unemployment` | 71.31 | 0.302 | yes | 1.00 | -0.0281 (0.0500) | -0.0285 (0.0353) | +0.2724 (0.2786) | -1.3% |
| `okun_law` | `gdp_growth` | 18.34 | 0.175 | yes | 1.00 | -0.0769 (0.0106) | -0.0608 (0.0057) | -0.0938 (0.0083) | +21.0% |
| `india_monsoon_gsdp` | `monsoon_rain_anom_pct` | 33.00 | 0.456 | yes | 1.07 | +0.0218 (0.0098) | -0.0014 (0.0083) | -0.0059 (0.0138) | -106.6% |
| `taylor_rule_global` | `lag_policy_rate` | 30.75 | 0.324 | yes | 1.47 | +0.6239 (0.0298) | +0.5208 (0.0412) | +0.5185 (0.0294) | -16.5% |
| `erpt_global` | `fx_dep_yoy` | 40.24 | 0.206 | yes | 1.11 | +0.0187 (0.0039) | +0.0249 (0.0037) | +0.0213 (0.0053) | +33.4% |
| `bis_dsr_growth_drag` | `dsr_private` | 48.05 | 0.572 | yes | 1.00 | -0.2350 (0.0632) | -0.1818 (0.0303) | -0.1393 (0.0685) | +22.6% |
| `eu_hicp_energy_passthrough` | `hicp_energy` | 37.37 | 0.390 | yes | 1.54 | +0.1257 (0.0065) | +0.1129 (0.0064) | +0.1063 (0.0137) | -10.2% |

## 9. Real-Time Macro Revision Auditing (Philadelphia Fed RTDSM & India Rebase)

| Series | n | Mean Rev | Bias p | MAE | RMSE | corr(init) | corr(final) | Sign Flip | Type |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `gdp_qoq` | 243 | +0.4257 | 0.0007 | 1.4705 | 1.9808 | -0.196 | +0.265 | 7.0% | mixed |
| `defl_qoq` | 243 | +0.0992 | 0.0619 | 0.6218 | 0.8291 | -0.198 | +0.138 | 2.5% | noise |
| `cons_qoq` | 243 | +0.1933 | 0.0535 | 1.2102 | 1.5615 | -0.323 | +0.027 | 6.6% | noise |

| Revision Audit | Predictor | Beta First | Beta Final | Delta | Wald p | Flip | R2 Shift |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `us_cons_on_gdp_rtdsm` | `gdp_qoq_first` | +0.8963 | +0.8263 | -0.0700 | 0.6731 | no | 0.742 -> 0.693 |
| `us_cons_on_gdp_rtdsm` | `lag_cons_qoq_first` | -0.1993 | -0.1048 | +0.0945 | 0.1874 | no | 0.742 -> 0.693 |
| `us_gdp_ar1_rtdsm` | `lag_gdp_qoq_first` | +0.0352 | +0.0027 | -0.0325 | 0.9113 | no | 0.001 -> 0.000 |
| `us_defl_ar1_rtdsm` | `lag_defl_qoq_first` | +0.8036 | +0.8718 | +0.0682 | 0.3161 | no | 0.646 -> 0.760 |
| `india_gva_rebase_2011_vs_2022` | `deflator_inflation` | +0.3734 | -0.5319 | -0.9053 | 0.0000 | yes | 0.066 -> 0.271 |
| `india_gva_rebase_2011_vs_2022` | `lag_gva_growth` | -0.0619 | +0.0673 | +0.1292 | 0.4569 | yes | 0.066 -> 0.271 |

## 10. Equations Discovered by AutoLaw

- **global_inflation** (holdout `2020-2025`): `1.67 + 0.5594*(lag_inflation) + 0.1593*(hinge(excess_money_growth-7.81))` (RMSE = `4.52142`, R2 = `0.52587`).
- **global_debt_growth** (holdout `Low income`): `0.1136 + 0.1352*(investment_gdp)` (RMSE = `4.84476`, R2 = `-0.14478`).
- **india_headline_cpi** (holdout `post_2020_2025`): `0.1923 + 0.4665*(cpi_food_infl) + 0.3938*(cpi_misc_infl) + 0.1755*(cpi_fuel_infl)` (RMSE = `0.75282`, R2 = `0.81035`).
- **india_state_gsdp** (holdout `South`): `5.989 + 4.218*(temp_anom_c)` (RMSE = `4.79349`, R2 = `-0.10317`).
- **eu_hicp_headline** (holdout `CEE`): `0.02364 + 0.3839*(hicp_food) + 0.6133*(hicp_core)` (RMSE = `1.12612`, R2 = `0.91638`).
- **bis_dsr_growth** (holdout `2020_2026`): `-1.517 + 0.3858*(dsr_household) - 0.5878*(hinge(dsr_household-10.6)) + 0.4464*(hinge(wb_real_rate-2.94))` (RMSE = `2.54537`, R2 = `-1.29456`).
- **bis_taylor_rule** (holdout `EM`): `-0.5399 + 0.7855*(lag_policy_rate) + 0.2848*(inflation) + 0.1603*(gdp_growth)` (RMSE = `1.73489`, R2 = `0.82601`).
- **owid_emissions_growth** (holdout `2016-2025`): `-0.03575 + 0.5587*(d_log_gdp_pc)` (RMSE = `8.48219`, R2 = `0.16367`).

## 11. Real-Data Zero-Shot OOD Leaderboard (18 tasks, equal task weight)

| Model | Mean OOD RMSE | Mean OOD R2 | Median R2 | Static 90% | ACI 90% | ACI d(pp) | Wilcoxon p | DM W/T/L | 95% CI (dRMSE) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `pooled_ols` | 3.3363 | +0.1834 | +0.2112 | 0.836 | 0.898 | +6.20 | 1.0000 | 0/0/0 | [0.0, 0.0] |
| `ridge` | 3.3366 | +0.1832 | +0.2112 | 0.836 | 0.899 | +6.28 | 0.7989 | 7/7/4 | [-0.0001, 0.0008] |
| `fixed_effects` | 3.3374 | +0.1796 | +0.2111 | 0.835 | 0.898 | +6.26 | 0.6784 | 2/13/3 | [-0.0009, 0.0043] |
| `anchor_cv` | 3.3374 | +0.1796 | +0.2111 | 0.835 | 0.898 | +6.26 | 0.6784 | 2/13/3 | [-0.001, 0.0042] |
| `irm_linear` | 3.3560 | +0.1581 | +0.2116 | 0.832 | 0.898 | +6.67 | 0.4236 | 5/8/5 | [-0.0089, 0.0509] |
| `group_dro` | 3.3577 | +0.1253 | +0.2152 | 0.832 | 0.898 | +6.66 | 0.7337 | 7/6/5 | [-0.0139, 0.0652] |
| `autolaw` | 3.3893 | +0.1364 | +0.2112 | 0.838 | 0.898 | +6.04 | 0.1688 | 6/7/5 | [0.0014, 0.1384] |
| `hist_gbm` | 3.7973 | +0.1443 | +0.0590 | 0.789 | 0.899 | +11.01 | 0.0987 | 2/8/8 | [0.0167, 1.0455] |

### Conformal Coverage Calibration (Macro-Averaged 1/K per Task)

| Model | 50% | 70% | 80% | 90% | 95% |
| --- | ---: | ---: | ---: | ---: | ---: |
| `pooled_ols` | 41.3% | 61.1% | 72.2% | 83.6% | 89.8% |
| `fixed_effects` | 41.3% | 61.2% | 72.2% | 83.5% | 89.8% |
| `anchor_cv` | 41.3% | 61.2% | 72.2% | 83.5% | 89.8% |
| `group_dro` | 42.2% | 61.5% | 72.1% | 83.2% | 89.6% |
| `hist_gbm` | 37.8% | 55.9% | 65.8% | 78.9% | 85.5% |

## 12. Synthetic LucasBench (12 worlds)

| Model | Mean OOD RMSE | Mean OOD R2 | Median R2 | Skill (clip) | Mean Parent F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `group_dro` | 1.5569 | -0.8984 | +0.7139 | +0.1964 | 0.817 |
| `anchor_cv` | 1.5732 | -0.8638 | +0.6886 | +0.1176 | 0.817 |
| `pooled_ols` | 1.5784 | -0.8804 | +0.7390 | +0.1176 | 0.817 |
| `ridge` | 1.5792 | -0.8807 | +0.7381 | +0.1173 | 0.817 |
| `autolaw` | 1.5801 | -0.9308 | +0.7369 | +0.1222 | 0.818 |
| `fixed_effects` | 1.5816 | -0.8663 | +0.6886 | +0.1152 | 0.817 |
| `hist_gbm` | 1.6075 | -0.9422 | +0.8143 | +0.1432 | 0.817 |
| `irm_linear` | 1.8759 | -1.4160 | +0.4276 | -0.2042 | 0.817 |
| `icp_ols` | 2.1510 | -1.6508 | -0.0162 | -0.4415 | 0.273 |

## 13. Assumptions and Limitations

- **Pooled vs task-balanced leaderboard tests:** earlier versions pooled raw OOD rows where `us_counties` accounted for 46.3% of observations; `v1.2.0` uses equal-weight (`1/K`) task-level Wilcoxon signed-rank tests, per-task HLN Diebold-Mariano win/tie/loss counts, and macro-averaged conformal calibration.
- **`icp` vs `icp_robust`:** standard `icp` assumes IID residuals and can over-reject under serial or cross-sectional dependence; use `icp_robust` (KS + moving-block bootstrap) when Pesaran CD or HAC diagnostics trigger.
- **`fit_cce` vs `fit_ccemg`:** `CCEP` assumes homogeneous slopes across entities; `CCEMG` relaxes homogeneity at the cost of requiring longer per-entity histories.
- **`honest_did_bounds`:** implements a relative-magnitude `Delta^RM(M)` bound using the maximum consecutive pre-trend jump rather than full covariance-matrix FLCI optimization.
- **`unidentified` verdicts:** reflect genuine ambiguity (multiple non-overlapping invariant sets or fewer than two environments meeting `min_env_obs`), not software errors.

## 14. Flagship Econometrics (SVAR, Proxy-SVAR, TVP, DFM, SDID, GMM, FLCI, DML, ACI, PCMCI, SINDy)

- **India Cholesky SVAR(`p=2`, `n=142`)**: stable=`True` (`max_eig=0.96433`), AIC=`-1.44153`, BIC=`-1.0044`.
- **India Sign-Restricted SVAR (RWZ Haar QR)**: accepted **`61/600`** (`10.2%`).
- **US 150-year Proxy-SVAR (`JSTtrilemmaIV`)**: `n=41`, first-stage `F=3.0479` (`p=0.088718`, weak_iv=`True`).
- **Pooled 18-Economy Panel Proxy-SVAR (`JSTtrilemmaIV`, entity FE + AR 95% CI)**: `n=1923`, `entities=17`, first-stage `F=260.7908` (`p=0.0`, weak_iv=`False`), `impact=[1.0, 0.77949, 1.1255]`, `AR95={'stir': [1.0, 1.0], 'inflation': [0.4395, 1.1195], 'gdp_growth': [0.8255, 1.4655]}`.
- **India Minnesota BVAR (`lam1=0.2`)**: stable=`True` (`max_eig=0.9636`), RMSE=[0.67022, 4.28695, 0.16273].
- **US Deflator TVP-Regression (Kalman + RTS)**: `q_rel=0.0001`, `LR=15.346` (preferred=`True`), RMSE OLS `1.1629` -> TVP `1.06753`, `lag_defl`: `0.86249 -> 0.67314`.
- **US GDP Dynamic Factor Nowcast (DFM, real-time first-release indicators -> final vintage)**: `var_exp=0.4612`, `AR(1)=-0.0708`, OOS RMSE `1.28784` vs mean baseline `6.03023` (`R2=0.9542`).
- **Adaptive Conformal Inference (ACI, Gibbs-Candes 2021)** on RTDSM deflator shift (`target=90%`): static **`89.1%`** -> ACI **`88.2%`** (`-0.91 pp`, width `3.6529 -> 4.8681`).
- **Synthetic DiD (Inflation Targeting, balanced `1985-2012`)**: `n_treated=9`, `n_control=72`, `ATT=-5.05547` (`placebo SE=0.97929`, `p=0.0`).
- **HonestDiD FLCI (`Delta^SD(M)`, IT)**: `point=-1.15403`, `se=0.73822`, breakdown `M*_SD=0.0`.
- **Arellano-Bond Difference GMM (1-lag full IV, 150-yr JST inflation)**: `n=2540`, `entities=18`, `iv=9`, `coefs={'lag_inflation': 0.259943, 'gdp_growth': -0.334832}`, `Hansen J=15.0192` (`p=0.03575`), `AR(1) p=0.0681`, `AR(2) p=0.00064`.
- **Arellano-Bond GMM (1-lag collapsed IV, Roodman 2009)**: `iv=3`, `coefs={'lag_inflation': 0.479291, 'gdp_growth': 0.097357}`, `Hansen J=3.1271` (`p=0.077`), `AR(1) p=0.20273`, `AR(2) p=0.017`.
- **Arellano-Bond GMM (2-lag collapsed IV)**: `iv=4`, `coefs={'lag_inflation': 0.444591, 'lag2_inflation': -0.089623, 'gdp_growth': -0.268917}`, `Hansen J=4.2928` (`p=0.03827`), `AR(1) p=0.17012`, `AR(2) p=0.03562`.

### LucasBench v2 Full Leaderboard (42 worlds, 7 shift families)

| Model | Mean OOD RMSE | Median RMSE | Mean R2 | Median R2 | Skill (clip) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `pooled_ols` | 1.3930 | 1.1568 | +0.0853 | +0.6093 | +0.4387 |
| `ridge` | 1.3948 | 1.1609 | +0.0847 | +0.6091 | +0.4381 |
| `autolaw` | 1.3992 | 1.1707 | +0.0609 | +0.6040 | +0.4370 |
| `group_dro` | 1.4306 | 1.1687 | +0.0274 | +0.5695 | +0.4164 |
| `anchor_cv` | 1.4638 | 1.1686 | +0.0180 | +0.5769 | +0.3681 |
| `fixed_effects` | 1.4820 | 1.2542 | +0.0478 | +0.5645 | +0.3852 |
| `hist_gbm` | 1.7479 | 1.2514 | -0.1241 | +0.4772 | +0.2330 |
| `irm_linear` | 2.1030 | 1.5133 | -1.0398 | +0.4279 | -0.1077 |
| `icp_ols` | 3.1765 | 2.2925 | -2.1307 | -0.0849 | -0.6923 |
- **DML + Linear CATE (150-yr credit growth -> fwd GDP)**: `ATE=0.026078` (`se=0.014309`, `p=0.068387`), debt/GDP moderator interaction `0.012313` (`p=0.28392`).
- **PCMCI Invariant Lagged Graph (India monthly)**: `9` edges (`6` invariant >=60%: cpi_food_infl(t-1)->cpi_food_infl, cpi_misc_infl(t-1)->cpi_misc_infl, cpi_food_infl(t-2)->cpi_food_infl, iip_general_growth(t-1)->iip_general_growth, cpi_food_infl(t-2)->iip_general_growth, repo_rate(t-1)->repo_rate).
- **SINDy Difference Equations (India monthly)**: `d_cpi_general_infl = 0.4321 - 0.09886*(lag_cpi_general_infl)`; `d_iip_general_growth = 1.693 - 0.4412*(lag_iip_general_growth)`; `d_repo_rate = 0.08497 - 0.0169*(lag_repo_rate)`.

## Reproducibility

```bash
constance validate-laws --laws-dir laws --data-dir data
constance atlas --include-all --laws-dir laws --data-dir data --out docs/index.html --json-out docs/results.json
constance report --results docs/results.json --out docs/RESEARCH_BRIEF.md
python experiments/reproduce_report.py
```
