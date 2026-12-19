# Empirical Invariance of Macroeconomic Relationships

*Auto-generated from `docs/results.json` by `constance report`.*

## 1. Summary

This brief audits **35 macroeconomic relationships** across **12 official keyless datasets** (World Bank, BIS, US BEA, Eurostat, MoSPI eSankhyiki, NASA POWER, and Our World in Data).

- Verdict distribution: `conditional`: 16, `fragile`: 8, `spurious`: 11.
- Multiple testing (Benjamini-Hochberg on slope heterogeneity): **27 / 35** reject homogeneity at FDR < 5%.
- Sign flips between pooled OLS and Anchor regression (`gamma=5`): **3** (`india_phillips_monthly`, `india_rebase_gva`, `trade_growth`).

## 2. Highest- and Lowest-Scoring Relationships

| Law | Dataset | Verdict | Score | n | LOEO R2 | Sup-Wald Break | ICP |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `india_taylor_rule` | `india_monthly` | conditional | 0.86 | 142 | +0.934 | 2022.33 | identified |
| `taylor_rule_eras` | `bis_policy_rates` | conditional | 0.75 | 919 | +0.841 | 2008 | rejected |
| `long_inflation_persistence` | `bis_long_cpi` | conditional | 0.69 | 9056 | +0.976 | 1995.92 | rejected |
| `phillips_curve` | `world_panel` | conditional | 0.68 | 5503 | +0.472 | 2012 | rejected |
| `engel_structural_transform` | `world_panel` | conditional | 0.55 | 8671 | +0.562 | 1999 | rejected |
| `environmental_kuznets` | `owid_co2_panel` | conditional | 0.55 | 9886 | +0.807 | 2006 | rejected |
| `erpt_eras` | `bis_eer_panel` | conditional | 0.55 | 5562 | +0.975 | 2004.25 | rejected |
| `erpt_global` | `bis_eer_panel` | conditional | 0.55 | 5562 | +0.957 | 2004.25 | rejected |
| `india_food_passthrough` | `india_monthly` | conditional | 0.55 | 142 | +0.750 | 2018.75 | rejected |
| `taylor_rule_global` | `bis_policy_rates` | conditional | 0.55 | 919 | +0.818 | 2008 | rejected |
| `india_cpi_core_food` | `india_monthly` | spurious | 0.13 | 142 | -0.459 | 2018.25 | rejected |
| `finance_growth` | `world_panel` | spurious | 0.09 | 6190 | -0.010 | 2009 | rejected |
| `india_phillips_monthly` | `india_monthly` | spurious | 0.08 | 138 | -0.402 | 2018.25 | rejected |
| `wagner_law` | `world_panel` | spurious | 0.01 | 7814 | +0.018 | 2019 | rejected |
| `us_county_convergence` | `us_counties` | spurious | 0.00 | 35946 | -0.004 | 2021 | rejected |

## 3. Multi-Break Timelines (Bai-Perron, BIC-selected)

| Series | n | Breaks | Dates |
| --- | ---: | ---: | --- |
| India RBI repo rule (monthly, 2013-2025) | 143 | 2 | 2020.17, 2022.33 |
| US CPI persistence (1970-2025) | 666 | 1 | 1980.58 |
| India CPI persistence (1970-2025) | 663 | 0 | none |
| Global Taylor rule (41 central banks, annual) | 919 | 2 | 2007, 2021 |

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

## 7. Policy Case Studies and Cointegration

- **Inflation targeting staggered DID**: `n=6282`, `units=166`, Callaway-Sant'Anna `ATT = -0.93538` (`se=0.15444`, `p=0.0`), event-study `pretrend_p = 1.8e-05`.
- **Synthetic India (2015 FIT)**: `donors=95`, `pre_rmspe=1.93754`, `post_rmspe=1.08188`, `post_mean_gap=-0.12377`, `placebo_p=1.0`.
- **India monthly Granger network**: `repo_rate -> cpi_misc_infl` (p=0.0005); `cpi_misc_infl -> repo_rate` (p=0.0022); `cpi_general_infl -> repo_rate` (p=0.0050); `iip_general_growth -> cpi_misc_infl` (p=0.0079).
- **Cointegration (5% Engle-Granger)**: passed = ['us_cpi_persistence', 'in_cpi_persistence']; failed = ['india_cpi_food', 'india_repo_cpi', 'ekc_ind', 'ekc_usa', 'ekc_chn'].

## 8. Equations Discovered by AutoLaw

- **global_inflation** (holdout `2020-2025`): `1.67 + 0.5594*(lag_inflation) + 0.1593*(hinge(excess_money_growth-7.81))` (RMSE = `4.52142`, R2 = `0.52587`).
- **global_debt_growth** (holdout `Low income`): `0.1136 + 0.1352*(investment_gdp)` (RMSE = `4.84476`, R2 = `-0.14478`).
- **india_headline_cpi** (holdout `post_2020_2025`): `0.1923 + 0.4665*(cpi_food_infl) + 0.3938*(cpi_misc_infl) + 0.1755*(cpi_fuel_infl)` (RMSE = `0.75282`, R2 = `0.81035`).
- **india_state_gsdp** (holdout `South`): `5.989 + 4.218*(temp_anom_c)` (RMSE = `4.79349`, R2 = `-0.10317`).

## 9. Real-Data Zero-Shot OOD Leaderboard (10 tasks)

| Model | Mean OOD RMSE | Mean OOD R2 | Mean 90% Cov. |
| --- | ---: | ---: | ---: |
| `fixed_effects` | 2.9901 | +0.4998 | 0.859 |
| `anchor_cv` | 2.9901 | +0.4998 | 0.859 |
| `pooled_ols` | 2.9905 | +0.4996 | 0.859 |
| `ridge` | 2.9911 | +0.4994 | 0.859 |
| `irm_linear` | 3.0057 | +0.4929 | 0.860 |
| `autolaw` | 3.0065 | +0.4902 | 0.858 |
| `group_dro` | 3.0104 | +0.4841 | 0.846 |
| `hist_gbm` | 3.4575 | +0.3305 | 0.791 |

## 10. Synthetic LucasBench (12 worlds)

| Model | Mean OOD RMSE | Mean OOD R2 | Mean Parent F1 |
| --- | ---: | ---: | ---: |
| `group_dro` | 1.5569 | -0.8984 | 0.817 |
| `anchor_cv` | 1.5732 | -0.8638 | 0.817 |
| `pooled_ols` | 1.5784 | -0.8804 | 0.817 |
| `ridge` | 1.5792 | -0.8807 | 0.817 |
| `autolaw` | 1.5801 | -0.9308 | 0.818 |
| `fixed_effects` | 1.5816 | -0.8663 | 0.817 |
| `hist_gbm` | 1.6075 | -0.9422 | 0.817 |
| `irm_linear` | 1.8759 | -1.4160 | 0.817 |
| `icp_ols` | 2.1510 | -1.6508 | 0.273 |

## Reproducibility

```bash
constance validate-laws --laws-dir laws --data-dir data
constance atlas --include-all --laws-dir laws --data-dir data --out docs/index.html --json-out docs/results.json
constance report --results docs/results.json --out docs/RESEARCH_BRIEF.md
python experiments/reproduce_report.py
```
