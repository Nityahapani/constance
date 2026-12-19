# constance

[![CI](https://github.com/Nityahapani/constance/actions/workflows/ci.yml/badge.svg)](https://github.com/Nityahapani/constance/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/Nityahapani/constance)](https://github.com/Nityahapani/constance/releases)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Cross-environment invariance audits, structural break detection, local projections, quantile tail analysis, spatial/forecast diagnostics, invariant equation discovery, and out-of-distribution transfer benchmarks for macroeconomic relationships.

- **Live interactive atlas (10 tabs):** [https://nityahapani.github.io/constance/](https://nityahapani.github.io/constance/)
- **Releases & installable wheels:** [https://github.com/Nityahapani/constance/releases](https://github.com/Nityahapani/constance/releases)
- **Research brief (auto-generated):** [`docs/RESEARCH_BRIEF.md`](docs/RESEARCH_BRIEF.md)

Everything runs on CPU with Python >= 3.11 and uses public, keyless datasets (no API keys, no account signups, no paid services).

## Key findings (`v1.0.0`, 40 laws across 12 datasets / 148,063 rows)

- **32 of 40 macroeconomic relationships reject slope homogeneity at FDR < 5%** (`benjamini_hochberg`), with **19 `conditional`**, **9 `fragile`**, and **12 `spurious`** verdicts.
- **Break dates align with major monetary and financial events:**
  - `india_taylor_rule` (RBI repo rate, `2013-01` to `2025-12`) scores `0.86` (`loeo_r2 = +0.934`, `icp = identified`). Bai-Perron finds two breaks: `2020.17` (March 2020 emergency cut) and `2022.33` (May 2022 emergency hike).
  - `india_iip_decomp` (`india_monthly`, `n = 155`) ranks 3rd overall at `0.70` (`loeo_r2 = +0.955`, `icp = identified`, Sup-Wald break `2015.33`).
  - `us_long_cpi` (`bis_long_cpi`, 1970–2025) finds one break at `1980.58` (July 1980 Volcker disinflation peak).
  - `bis_taylor_rule` (41 central banks) finds two breaks at `2007` and `2021`.
  - `credit_boom_slowdown` (`bis_credit_gap`) flags `2007.75` (Q4 2007) and `carbon_growth_elasticity` (`owid_co2_panel`) flags `1974`.
- **Three laws flip sign between pooled OLS and Anchor regularization (`gamma=5`):** `india_phillips_monthly`, `india_rebase_gva`, and `trade_growth`.
- **Exchange-rate passthrough is 7.5x larger in emerging markets than advanced economies.** State-dependent Jorda local projections (`bis_eer_panel`, `n = 5,502` months) show that 3 months after a `+1pp` NEER depreciation, CPI moves `+0.0101pp` in AE vs `+0.0764pp` in EM (`diff p = 0.000001`).
- **Credit booms concentrate risk in the lower GDP tail.** Quantile invariance on `bis_credit_gap` gives `tail_instability_ratio = 4.72` (warning `>= 2.0`), vs `4.08` for `india_food_passthrough`, `1.97` for `okun_law`, and `1.64` for `phillips_curve`.
- **Cross-sectional dependence is pervasive in macro panels (`spatial.py`).** Pesaran CD finds `CD = 96.77` (`avg|ρ| = 0.306`, `p = 0`) on `world_panel` Phillips, `CD = 20.81` (`avg|ρ| = 0.175`, `p = 0`) on Okun, and `CD = 41.82` (`avg|ρ| = 0.563`, `p = 0`) on `india_states` monsoon anomalies. Predictor VIF on `phillips` stays benign (`1.001–1.009`, condition number `1.102`).
- **Linear and invariant-risk models beat gradient-boosted trees on real macro shift tasks (`forecast.py`).** Across 10 zero-shot transfer benchmarks, `fixed_effects` and `anchor_cv` tie at mean OOD `RMSE = 2.9901` (`R² = +0.4998`, 90% coverage `0.859`) vs `hist_gbm` at `RMSE = 3.4575` (`R² = +0.3305`, coverage `0.791`). On `phillips_pre2020_to_post` (`n = 978`), Harvey-Leybourne-Newbold Diebold-Mariano compares OLS vs HistGBM (`stat = -1.2368`, `p = 0.2165`, `mean_diff = -0.7319`), and conformal coverage closely tracks nominal levels (`95%→95.19%`, `90%→91.10%`, `80%→80.16%`, `70%→69.12%`, `50%→47.03%`).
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

## Policy case studies, causal graphs, and cointegration

- **Inflation targeting staggered DID (`166` countries, `32` IMF-verified adopters, `1985–2025`):** Callaway-Sant'Anna reports `ATT = -0.94 pp` (`se = 0.15`, `p < 0.001`), while the event study flags `pretrend p = 0.000018`, reproducing the pre-adoption disinflation pattern noted by Ball & Sheridan (2005).
- **Synthetic control for India's 2015 Flexible Inflation Targeting (`95` never-treated donors):** `post_mean_gap = -0.12 pp`, `pre_rmspe = 1.94`, `post_rmspe = 1.08`, `placebo_p = 1.00`.
- **India monthly Granger network (`2013–2025`):** bidirectional `repo_rate <-> cpi_misc_infl` (`p = 0.0005` / `0.0022`), `cpi_general_infl -> repo_rate` (`p = 0.0050`), and `iip_general_growth -> cpi_misc_infl` (`p = 0.0079`).
- **Global invariant PC skeleton (`3` eras):** `inflation -- excess_money_growth` (`freq = 1.00`) and `excess_money_growth -- gdp_growth` (`freq = 1.00`) stay present across all eras.
- **Engle-Granger cointegration audit (5%):** `us_cpi_persistence` and `in_cpi_persistence` pass, whereas `india_cpi_food`, `india_repo_cpi`, `ekc_ind`, `ekc_usa`, and `ekc_chn` fail.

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

## Top audited laws (of 40)

| Law | Dataset | Verdict | Score | n | LOEO R² | Break | ICP |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `india_taylor_rule` | `india_monthly` | conditional | 0.86 | 142 | +0.934 | 2022.33 | identified |
| `taylor_rule_eras` | `bis_policy_rates` | conditional | 0.75 | 919 | +0.841 | 2008 | rejected |
| `india_iip_decomp` | `india_monthly` | conditional | 0.70 | 155 | +0.955 | 2015.33 | identified |
| `long_inflation_persistence` | `bis_long_cpi` | conditional | 0.69 | 9,056 | +0.976 | 1995.92 | rejected |
| `phillips_curve` | `world_panel` | conditional | 0.68 | 5,503 | +0.472 | 2012 | rejected |
| `engel_structural_transform` | `world_panel` | conditional | 0.55 | 8,671 | +0.562 | 1999 | rejected |
| `environmental_kuznets` | `owid_co2_panel` | conditional | 0.55 | 9,886 | +0.807 | 2006 | rejected |
| `erpt_eras` | `bis_eer_panel` | conditional | 0.55 | 5,562 | +0.975 | 2004.25 | rejected |
| `erpt_global` | `bis_eer_panel` | conditional | 0.55 | 5,562 | +0.957 | 2004.25 | rejected |
| `india_food_passthrough` | `india_monthly` | conditional | 0.55 | 142 | +0.750 | 2018.75 | rejected |
| `us_county_pop_growth` | `us_county_income` | conditional | 0.51 | 34,140 | +0.433 | 2000 | rejected |

New in `0.9.0`/`1.0.0` (5 laws): `india_iip_decomp` (`conditional`, `0.70`), `us_county_pop_growth` (`conditional`, `0.51`), `fx_reserves_inflation` (`conditional`, `0.33`, `n = 5,384`), `female_lfpr_income` (`fragile`, `0.19`, `n = 6,630`), and `india_fuel_food_cpi` (`spurious`, `0.17`, `n = 141`). Full 40-law tables are in `docs/index.html`, `docs/results.json`, `docs/RESEARCH_BRIEF.md`, and `docs/tables.tex`.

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

## Install & quickstart

Install directly from the latest [GitHub Release](https://github.com/Nityahapani/constance/releases/latest) wheel:

```bash
pip install https://github.com/Nityahapani/constance/releases/download/v1.0.0/constance-1.0.0-py3-none-any.whl
python -m constance --version
```

Or install from source for development and full reproduction:

```bash
git clone https://github.com/Nityahapani/constance.git
cd constance
pip install -e ".[dev]"

python examples/quickstart.py
constance validate-laws --laws-dir laws --data-dir data
constance leaderboard --data-dir data
constance bench --n-per-env 120
constance case-studies --data-dir data
constance atlas --include-all --laws-dir laws --data-dir data --out docs/index.html --json-out docs/results.json
constance report --results docs/results.json --out docs/RESEARCH_BRIEF.md
python experiments/reproduce_report.py
pytest -v
```

Refresh all 12 snapshots from public endpoints:

```bash
constance fetch --dataset all --data-dir data
```

## Releases

Every `v*` tag triggers `.github/workflows/release.yml`, which validates all 40 law specs, runs pytest, builds the wheel and sdist (`python -m build`), and attaches `dist/*`, `docs/index.html`, `docs/RESEARCH_BRIEF.md`, and `docs/tables.tex` to the GitHub Release.

| Release | Highlights |
| --- | --- |
| `v1.0.0` | Stable release, PEP 561 `py.typed`, `python -m constance`, `--version`, updated docs & isolated wheel test |
| `v0.9.0` | `spatial.py`, `forecast.py`, 5 new laws (40 total), automated release workflow |
| `v0.8.0` | `report.py`, `constance report`, `constance case-studies`, `docs/RESEARCH_BRIEF.md` |
| `v0.7.0` | `synth.py`, `coint.py`, `causality.py`, `case_studies.py`, 10th atlas tab |
| `v0.6.0` | `LucasBench` 12 worlds, 10-task real leaderboard, `tables.tex`, 5 standalone SVGs |
| `v0.5.0` | 12 keyless datasets (`148,063` rows), 35 validated YAML laws |
| `v0.4.0` | `did.py`, `regimes.py`, `quantile.py`, `robustness.py`, `invariant_ml.py` |
| `v0.3.0` | `panel.py`, `nonlinear_icp`, `select_anchor_gamma`, BIS/India monthly panels, atlas v2 |
| `v0.2.0` | `phase.py`, `counterfactual.py`, US counties, EU NUTS-3, India rebase GVA |
| `v0.1.0` | Initial invariance engine, ICP/Anchor, conformal, AutoLaw, CLI, static atlas |

## Modules (`src/constance/`)

- `ols.py` — `fit_ols` (`hc1`/`hc3`/`hac`), `chow_test`, `sup_wald_test`
- `panel.py` — `fit_panel_fe` (one-way/two-way FE; entity/time/twoway CGM/Driscoll-Kraay SEs), `wild_cluster_bootstrap`, `fit_2sls`
- `spatial.py` — `pesaran_cd_test`, `collinearity_diagnostics`, `build_group_leaveout_mean`
- `did.py` — `event_study`, `callaway_santanna` staggered ATT(g, t)
- `synth.py` — `synthetic_control` (SLSQP simplex weights + in-space placebo RMSPE ratios)
- `coint.py` — `adf_test`, `engle_granger_coint`
- `causality.py` — `granger_test`, `granger_network`, `invariant_pc_skeleton`
- `regimes.py` — `bai_perron_breaks` (DP + BIC), `local_projections`, `state_dependent_lp`
- `quantile.py` — `fit_quantile` (HiGHS LP), `quantile_invariance_profile`
- `robustness.py` — `benjamini_hochberg`, `holm_bonferroni`, `jackknife_env_sensitivity`, `spec_curve`
- `invariant_ml.py` — `fit_irm_linear`, `fit_group_dro_linear`
- `invariance.py` — `icp`, `nonlinear_icp`, `anchor_regression`, `select_anchor_gamma`, `audit_law`
- `conformal.py` — `split_conformal_interval`, `env_weighted_conformal_interval`, `conformal_coverage_report`
- `forecast.py` — `diebold_mariano_test` (HLN finite-sample), `conformal_calibration_curve`
- `autolaw.py` — `discover_laws`, `add_time_transforms`, `check_scale_invariance`, `check_unit_tags`
- `phase.py` / `counterfactual.py` — regime phase diagrams, rolling slopes, counterfactual shift simulation
- `case_studies.py` — IT staggered DID, Synthetic India 2015 FIT, Granger, PC skeleton, cointegration suite
- `bench.py` — 12-world synthetic benchmark, 10-task real OOD leaderboard, AutoLaw discovery suite, diagnostics suite
- `report.py` / `atlas.py` / `cli.py` / `__main__.py` — Markdown brief generator, 10-tab static HTML atlas, CLI & module entrypoint
- `data.py` / `laws.py` / `types.py` / `py.typed` — keyless loaders, YAML law schema validation, shared result types, PEP 561 marker

## Documentation & citation

- Interactive atlas (10 tabs, zero external dependencies): [`https://nityahapani.github.io/constance/`](https://nityahapani.github.io/constance/)
- Research brief: `docs/RESEARCH_BRIEF.md`
- Methodology and data sources: `docs/methodology.md`
- LaTeX report tables and standalone SVG figures: `docs/tables.tex`, `docs/figures/`
- Contributing: `CONTRIBUTING.md` | Changelog: `CHANGELOG.md` | Citation: `CITATION.cff`

## License

MIT — 2026 Nitya Hapani.
