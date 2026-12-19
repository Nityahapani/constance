# constance

Cross-environment invariance audits, structural break detection, local projections, quantile tail analysis, invariant equation discovery, and out-of-distribution transfer benchmarks for macroeconomic relationships.

Live atlas: **https://nityahapani.github.io/constance/**

Everything runs on CPU with Python >= 3.11 and uses public, keyless datasets (no API keys, no account signups, no paid services).

## Key findings (`0.6.0`, 35 laws across 12 datasets / 148,063 rows)

- **27 of 35 macroeconomic relationships reject slope homogeneity at FDR < 5%** (`benjamini_hochberg`), with 16 `conditional`, 8 `fragile`, and 11 `spurious` verdicts.
- **Break dates align with major monetary and financial events:**
  - `india_taylor_rule` (RBI repo rate, `2013-01` to `2025-12`) scores `0.86` (`loeo_r2 = +0.934`, `icp = identified`). Bai-Perron finds two breaks: `2020.17` (March 2020 emergency cut) and `2022.33` (May 2022 emergency hike).
  - `us_long_cpi` (`bis_long_cpi`, 1970–2025) finds one break at `1980.58` (July 1980 Volcker disinflation peak).
  - `bis_taylor_rule` (41 central banks) finds two breaks at `2007` and `2021`.
  - `credit_boom_slowdown` (`bis_credit_gap`) flags `2007.75` (Q4 2007) and `carbon_growth_elasticity` (`owid_co2_panel`) flags `1974`.
- **Three laws flip sign under Anchor regularization (`gamma=5`):**
  - `india_rebase_gva`: `-0.177` (OLS) to `+0.069` (Anchor)
  - `india_phillips_monthly`: `-0.005` to `+0.088`
  - `trade_growth`: `+0.022` to `-0.136`
- **Exchange-rate passthrough is 7.5x larger in emerging markets than advanced economies.** State-dependent Jorda local projections (`bis_eer_panel`, `n = 5,502` months) show that 3 months after a `+1pp` NEER depreciation, CPI moves `+0.0101pp` in AE vs `+0.0764pp` in EM (`diff p = 0.000001`).
- **Credit booms concentrate risk in the lower GDP tail.** Quantile invariance on `bis_credit_gap` gives `tail_instability_ratio = 4.72`: at `tau = 0.10` the credit-gap slope is `-0.063` across both AE and EM (`std = 0.0007`), vs `-0.012` at the median and `+0.018` at `tau = 0.90`.
- **Linear and invariant-risk models beat gradient-boosted trees on real macro shift tasks.** Across 10 zero-shot transfer benchmarks, `fixed_effects` and `anchor_cv` tie at mean OOD `RMSE = 2.9901` (`R² = +0.4998`, 90% coverage `0.859`) vs `hist_gbm` at `RMSE = 3.4575` (`R² = +0.3305`, coverage `0.791`). On synthetic Track A (`12 worlds`), `group_dro` ranks first (`RMSE = 1.5569`).
- **Specification curves quantify consensus vs fragility.** `okun_law` (48 specs) keeps the same sign in `100%` of specs (`median = -0.0762`, `81% p < 0.05`). `debt_growth` (72 specs) splits `50%` same sign (`median = -0.0007`, `14% p < 0.05`). `phillips_curve` (72 specs) shows `0% p < 0.05` (`median = -0.0044`).

<p align="center">
  <img src="docs/figures/erpt_fx_to_cpi_ae_vs_em.svg" alt="State-dependent exchange-rate passthrough IRF: AE vs EM" width="49%"/>
  <img src="docs/figures/credit_gap_quantile_tail.svg" alt="Credit-gap quantile tail invariance across AE and EM" width="49%"/>
</p>

<p align="center">
  <img src="docs/figures/okun_law_spec_curve.svg" alt="Okun law specification curve" width="49%"/>
  <img src="docs/figures/debt_growth_spec_curve.svg" alt="Debt-growth specification curve" width="49%"/>
</p>

<p align="center">
  <img src="docs/figures/it_event_study.svg" alt="Inflation targeting adoption event study" width="49%"/>
  <img src="docs/figures/synth_india_fit.svg" alt="Synthetic control for India 2015 inflation targeting" width="49%"/>
</p>

## Policy case studies, causal graphs, and cointegration (`0.7.0`)

- **Inflation targeting staggered DID (`166` countries, `32` IMF-verified adopters, `1985–2025`):** Callaway-Sant'Anna reports `ATT = -0.94 pp` (`se = 0.15`, `p < 0.001`), while the event study flags `pretrend p = 0.000018` (`k = -5: +5.18` down to `k = -2: +1.16`), reproducing the pre-adoption disinflation pattern noted by Ball & Sheridan (2005).
- **Synthetic control for India's 2015 Flexible Inflation Targeting (`95` never-treated donors):** `post_mean_gap = -0.12 pp`, `pre_rmspe = 1.94`, `post_rmspe = 1.08`, `placebo_p = 1.00`.
- **India monthly Granger network (`2013–2025`):** bidirectional `repo_rate <-> cpi_misc_infl` (`p = 0.0005` / `0.0023`), `cpi_general_infl -> repo_rate` (`p = 0.005`), and `cpi_food_infl -> iip_general_growth` (`lag = 2`, `p = 0.008`).
- **Global invariant PC skeleton (`3` eras):** `inflation -- excess_money_growth` (`freq = 1.00`) and `excess_money_growth -- gdp_growth` (`freq = 1.00`) stay present across all eras; `gdp_growth -- unemployment` holds in `0.67`.
- **Engle-Granger cointegration audit:** `ekc_ind` (`-2.06`), `ekc_usa` (`-1.07`), and `ekc_chn` (`-2.86`) fail cointegration at 5%, whereas `us_cpi_persistence` (`-16.80`) and `in_cpi_persistence` (`-10.63`) pass.

## Bundled datasets (`data/`, 23 MB total)

| Dataset | Rows | Scope | Source |
| --- | ---: | --- | --- |
| `world_panel.csv` | 12,544 | 217 economies, 25 indicators, 1970–2025 | World Bank Open Data bulk CSV ZIP |
| `us_counties.csv` | 43,590 | Real county GDP panel | US BEA `CAGDP1.zip` |
| `us_county_income.csv` | 37,319 | 3,149 counties, 5-year waves, 1970–2025 | US BEA `CAINC1.zip` |
| `eu_nuts3.csv` | 16,598 | NUTS-3 regional GDP panel | Eurostat `nama_10r_3gdp` |
| `owid_co2_panel.csv` | 14,718 | 223 countries, CO2 and energy, 1960–2025 | Our World in Data (`owid/co2-data`) |
| `bis_long_cpi.csv` | 9,759 | 15 economies, monthly CPI, 1970–2025 | BIS SDMX v2 `WS_LONG_CPI` |
| `bis_eer_panel.csv` | 5,907 | 15 economies, NEER + CPI, 1994–2025 | BIS SDMX v2 `WS_EER` + `WS_LONG_CPI` |
| `bis_credit_gap.csv` | 5,820 | 44 economies, quarterly credit-to-GDP gap | BIS SDMX v2 `WS_CREDIT_GAP` + WB |
| `bis_policy_rates.csv` | 1,076 | 41 central banks joined with WB inflation/GDP | BIS SDMX v2 `WS_CBPOL` + WB |
| `india_states.csv` | 420 | State GSDP and monsoon/temperature anomalies | MoSPI eSankhyiki NAS + NASA POWER |
| `india_rebase_gva.csv` | 159 | Sectoral GVA across `2011-12` and `2022-23` bases | MoSPI eSankhyiki NAS |
| `india_monthly.csv` | 156 | Monthly CPI, IIP, and RBI repo rate (`2013–2025`) | MoSPI eSankhyiki + BIS `M.IN` |

## Top audited laws (of 35)

| Law | Dataset | Verdict | Score | n | LOEO R² | Break | ICP |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `india_taylor_rule` | `india_monthly` | conditional | 0.86 | 142 | +0.934 | 2022.33 | identified |
| `taylor_rule_eras` | `bis_policy_rates` | conditional | 0.75 | 919 | +0.841 | 2008 | rejected |
| `long_inflation_persistence` | `bis_long_cpi` | conditional | 0.69 | 9,056 | +0.976 | 1995.92 | rejected |
| `phillips_curve` | `world_panel` | conditional | 0.68 | 5,503 | +0.472 | 2012 | rejected |
| `engel_structural_transform` | `world_panel` | conditional | 0.55 | 8,671 | +0.562 | 1999 | rejected |
| `environmental_kuznets` | `owid_co2_panel` | conditional | 0.55 | 9,886 | +0.807 | 2006 | rejected |
| `erpt_eras` | `bis_eer_panel` | conditional | 0.55 | 5,562 | +0.975 | 2004.25 | rejected |
| `erpt_global` | `bis_eer_panel` | conditional | 0.55 | 5,562 | +0.957 | 2004.25 | rejected |
| `india_food_passthrough` | `india_monthly` | conditional | 0.55 | 142 | +0.750 | 2018.75 | rejected |
| `taylor_rule_global` | `bis_policy_rates` | conditional | 0.55 | 919 | +0.818 | 2008 | rejected |
| `preston_curve` | `world_panel` | conditional | 0.51 | 10,475 | +0.428 | 1993 | rejected |
| `credit_gap_ae_em` | `bis_credit_gap` | fragile | 0.45 | 926 | -0.178 | 2007 | rejected |

Full 35-law tables and environment breakdowns are in `docs/index.html`, `docs/results.json`, and `docs/tables.tex`.

## Real-data zero-shot OOD leaderboard (10 tasks)

| Model | Mean OOD RMSE | Mean OOD R² | Mean 90% Cov. |
| --- | ---: | ---: | ---: |
| `fixed_effects` | 2.9901 | +0.4998 | 0.859 |
| `anchor_cv` | 2.9901 | +0.4998 | 0.859 |
| `pooled_ols` | 2.9905 | +0.4996 | 0.859 |
| `ridge` | 2.9911 | +0.4994 | 0.859 |
| `irm_linear` | 3.0057 | +0.4929 | 0.860 |
| `autolaw` | 3.0065 | +0.4902 | 0.858 |
| `group_dro` | 3.0104 | +0.4841 | 0.846 |
| `hist_gbm` | 3.4575 | +0.3305 | 0.791 |

## Synthetic benchmark (12 worlds, `seed=42`, `n_per_env=120`)

All 12 worlds match their expected verdicts across 9 estimators.

| Model | Mean OOD RMSE | Mean OOD R² | Mean Parent F1 |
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

## Quickstart

```bash
pip install -e ".[dev]"

python examples/quickstart.py
constance validate-laws --laws-dir laws --data-dir data
constance leaderboard --data-dir data
constance bench --n-per-env 120
constance atlas --include-all --laws-dir laws --data-dir data --out docs/index.html --json-out docs/results.json
python experiments/reproduce_report.py
pytest -v
```

Refresh all 12 snapshots from public endpoints:

```bash
constance fetch --dataset all --data-dir data
```

## Modules (`src/constance/`)

- `ols.py` — `fit_ols` (`hc1`/`hc3`/`hac`), `chow_test`, `sup_wald_test`
- `panel.py` — `fit_panel_fe` (one-way/two-way FE; entity/time/twoway CGM/Driscoll-Kraay SEs), `wild_cluster_bootstrap`, `fit_2sls`
- `did.py` — `event_study`, `callaway_santanna` staggered ATT(g, t)
- `regimes.py` — `bai_perron_breaks` (DP + BIC), `local_projections`, `state_dependent_lp`
- `quantile.py` — `fit_quantile` (HiGHS LP), `quantile_invariance_profile`
- `robustness.py` — `benjamini_hochberg`, `holm_bonferroni`, `jackknife_env_sensitivity`, `spec_curve`
- `invariant_ml.py` — `fit_irm_linear`, `fit_group_dro_linear`
- `invariance.py` — `icp`, `nonlinear_icp`, `anchor_regression`, `select_anchor_gamma`, `audit_law`
- `conformal.py` — `split_conformal_interval`, `env_weighted_conformal_interval`, `conformal_coverage_report`
- `autolaw.py` — `discover_laws`, `add_time_transforms`, `check_scale_invariance`, `check_unit_tags`
- `phase.py` / `counterfactual.py` — regime phase diagrams, rolling slopes, counterfactual shift simulation
- `bench.py` — 12-world synthetic benchmark, 10-task real OOD leaderboard, AutoLaw discovery suite, diagnostics suite

## Documentation & citation

- Interactive atlas (10 tabs, zero external dependencies): [`https://nityahapani.github.io/constance/`](https://nityahapani.github.io/constance/)
- Methodology and data sources: `docs/methodology.md`
- LaTeX report tables and standalone SVG figures: `docs/tables.tex`, `docs/figures/`
- Contributing: `CONTRIBUTING.md` | Changelog: `CHANGELOG.md` | Citation: `CITATION.cff`

## License

MIT — 2026 Nitya Hapani.
