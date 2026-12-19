# constance

[![CI](https://github.com/Nityahapani/constance/actions/workflows/ci.yml/badge.svg)](https://github.com/Nityahapani/constance/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/Nityahapani/constance)](https://github.com/Nityahapani/constance/releases)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Cross-environment invariance audits, structural break detection, local projections, quantile tail analysis, Pesaran CCE, HonestDiD sensitivity bounds, real-time macro revision auditing, forecast comparison, invariant equation discovery, and out-of-distribution transfer benchmarks for macroeconomic relationships.

- **Live interactive atlas (13 tabs):** [https://nityahapani.github.io/constance/](https://nityahapani.github.io/constance/)
- **Releases & installable wheels:** [https://github.com/Nityahapani/constance/releases](https://github.com/Nityahapani/constance/releases)
- **Research brief (auto-generated):** [`docs/RESEARCH_BRIEF.md`](docs/RESEARCH_BRIEF.md)

Everything runs on CPU with Python >= 3.11 and uses public, keyless datasets (no API keys, no account signups, no paid services).

## Key findings (`v1.1.0`, 67 laws across 15 datasets / 152,813 rows)

- **47 of 67 macroeconomic relationships reject slope homogeneity at FDR < 5%** (`benjamini_hochberg`), with **35 `conditional`**, **16 `fragile`**, **14 `spurious`**, and **2 `unidentified`** verdicts.
- **Break dates align with major monetary and financial events:**
  - `india_taylor_rule` (`india_monthly`, `2013–2025`) ranks #1 at `0.86` (`loeo_r2 = +0.934`, `icp = identified`). Bai-Perron flags `2020.17` and `2022.33`.
  - `bis_dsr_persistence` (`bis_dsr`, `n = 3,380`) ranks #2 at `0.80` (`loeo_r2 = +1.000`, `icp = identified`, break `2020`).
  - `eu_hicp_persistence` (`eu_hicp`, `n = 961`) ranks #3 at `0.75` (`loeo_r2 = +0.543`, break `2021`).
  - `us_long_cpi` (`bis_long_cpi`, 1970–2025) flags `1980.58`; `bis_taylor_rule` flags `2007` and `2021`.
- **Three laws flip sign between pooled OLS and Anchor regularization (`gamma=5`):** `india_phillips_monthly`, `india_rebase_gva`, and `trade_growth`.
- **Cross-sectional dependence is universal, and Pesaran (2006) CCE sharply shifts several flagship slopes (`panel.py`, `spatial.py`):**
  - All 7 audited panels reject Pesaran CD at 5% (`avg |ρ| = 0.175` to `0.572`).
  - `india_monsoon_gsdp` collapses by **`-106.6%`** (`+0.0218` FE → `-0.0014` CCE), showing common regional shocks drive most of the pooled slope.
  - `erpt_global` strengthens by **`+33.4%`** (`+0.0187` → `+0.0249`); `bis_dsr_growth_drag` moderates by **`+22.6%`** (`-0.2350` → `-0.1818`, DK SE halves from `0.0632` → `0.0303`); `okun_law` shifts `+21.0%` (`-0.0769` → `-0.0608`); `phillips_curve` remains flat (`-0.0281` → `-0.0285`).
- **Real-time macro revisions meaningfully shift levels and base-year regressions (`revisions.py`):**
  - Across `243` quarterly Philadelphia Fed RTDSM vintages (`1966:Q1–2026:Q3` vs `2026Q4` final), US real GDP growth is revised up by **`+0.4257 pp`** annualized (`bias p = 0.0007`, `MAE = 1.47 pp`, `7.0%` sign flips, `mixed`). Deflator (`+0.10 pp`, `corr_init = -0.198`) and consumption (`+0.19 pp`, `corr_init = -0.323`, `6.6%` sign flips) exhibit classic `noise` patterns.
  - On `india_rebase_gva` (`2011-12` vs `2022-23` NAS base), `deflator_inflation` flips sign from **`+0.3734` to `-0.5319`** (`Δ = -0.9053`, `Wald p = 0.0000`, `R²: 0.066 → 0.271`).
- **Inflation targeting DID consensus and HonestDiD sensitivity:** Callaway–Sant'Anna (`ATT = -0.935`, `se = 0.154`) and Sun–Abraham IW (`ATT = -0.870`, `se = 0.260`, `p = 0.0008`) agree closely — yet the event study rejects pre-trends (`p = 1.8e-5`) and Rambachan–Roth HonestDiD returns breakdown **`M* = 0.0`**, quantifying Ball & Sheridan (2005) mean reversion.
- **High-shift OOD transfer separates linear/invariant models from gradient-boosted trees (`bench.py`, `forecast.py`):** Across **14 real OOD tasks** (including adversarial `phillips_tail_surge` and `credit_crisis_shock`), `fixed_effects` and `anchor_cv` tie at **`RMSE = 3.2157`** (`median R² = +0.6048`) vs `hist_gbm` at **`3.8915`** (`median R² = +0.0738`, 95% CI `ΔRMSE = [+0.1122, +1.4102]`). Pooled conformal coverage tracks nominal levels (`50%→46.7%`, `70%→64.7%`, `80%→75.5%`, `90%→87.0%`, `95%→93.5%`).
- **Synthetic `LucasBench` (12 worlds) median R² and clipped skill score resolve negative raw means:** `group_dro` ranks #1 in both RMSE (`1.5569`) and clipped skill (`+0.1964`, `median R² = +0.7139`), vs `anchor_cv` (`+0.1176`), `pooled_ols` (`+0.1176`), `irm_linear` (`-0.2042`), and `icp_ols` (`-0.4415`).
- **Exchange-rate passthrough & credit tails:** 3 months after a `+1pp` NEER depreciation, CPI moves `+0.0101pp` in AE vs `+0.0764pp` in EM (`diff p = 0.000001`). `credit_gap_ae_em` shows `tail_instability_ratio = 4.72` (warning `>= 2.0`).

<p align="center">
  <img src="docs/figures/erpt_fx_to_cpi_ae_vs_em.svg" alt="State-dependent exchange-rate passthrough IRF: AE vs EM" width="49%"/>
  <img src="docs/figures/credit_gap_quantile_tail.svg" alt="Credit-gap quantile tail invariance across AE and EM" width="49%"/>
</p>

<p align="center">
  <img src="docs/figures/honest_did_curve.svg" alt="HonestDiD sensitivity bounds for inflation targeting" width="49%"/>
  <img src="docs/figures/rtdsm_revisions.svg" alt="Philadelphia Fed RTDSM US GDP first release vs 2026Q4 final" width="49%"/>
</p>

<p align="center">
  <img src="docs/figures/dm_pvalue_heatmap.svg" alt="Pairwise Diebold-Mariano p-value heatmap" width="49%"/>
  <img src="docs/figures/conformal_calibration.svg" alt="Conformal calibration reliability curve" width="49%"/>
</p>

## Bundled datasets (`data/`, 15 official keyless snapshots)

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
| `bis_dsr.csv` | 3,508 | 32 economies, Private/HH/NFC DSR + WB macro | BIS SDMX v2 `WS_DSR` + WB |
| `bis_policy_rates.csv` | 1,076 | 41 central banks joined with WB inflation/GDP | BIS SDMX v2 `WS_CBPOL` + WB |
| `eu_hicp.csv` | 999 | European HICP headline, food, energy, core | Eurostat `prc_hicp_aind` |
| `india_states.csv` | 420 | State GSDP and monsoon/temperature anomalies | MoSPI eSankhyiki NAS + NASA POWER |
| `rtdsm_vintages.csv` | 243 | US GDP, deflator, consumption (`1966–2026` vintages) | Philadelphia Fed RTDSM (`ROUTPUT`/`P`/`RCON`) |
| `india_rebase_gva.csv` | 159 | Sectoral GVA across `2011-12` and `2022-23` bases | MoSPI eSankhyiki NAS |
| `india_monthly.csv` | 156 | Monthly CPI, IIP, and RBI repo rate (`2013–2025`) | MoSPI eSankhyiki + BIS `M.IN` |

## Real-data zero-shot OOD leaderboard (14 tasks)

| Model | Mean OOD RMSE | Mean OOD R² | Median R² | 90% Cov. | DM p vs OLS | 95% CI (ΔRMSE) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `fixed_effects` | 3.2157 | +0.4566 | +0.6048 | 0.830 | 0.0000 | `[-0.0019, 0.0016]` |
| `anchor_cv` | 3.2157 | +0.4566 | +0.6048 | 0.830 | 0.0000 | `[-0.0017, 0.0013]` |
| `pooled_ols` | 3.2158 | +0.4565 | +0.6054 | 0.831 | 1.0000 | `[0.0, 0.0]` |
| `ridge` | 3.2162 | +0.4564 | +0.6054 | 0.831 | 0.0000 | `[-0.0001, 0.0011]` |
| `group_dro` | 3.2249 | +0.4457 | +0.5799 | 0.825 | 0.0000 | `[-0.0194, 0.0538]` |
| `irm_linear` | 3.2328 | +0.4516 | +0.6063 | 0.825 | 0.0000 | `[-0.0179, 0.0573]` |
| `autolaw` | 3.2700 | +0.4454 | +0.6053 | 0.833 | 0.0000 | `[-0.0001, 0.1407]` |
| `hist_gbm` | 3.8915 | +0.2073 | +0.0738 | 0.776 | 0.0000 | `[0.1122, 1.4102]` |

## Synthetic benchmark (12 worlds, `seed=42`, `n_per_env=120`)

| Model | Mean OOD RMSE | Mean OOD R² | Median R² | Skill (clip) | Mean Parent F1 |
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

## Install & quickstart

```bash
git clone https://github.com/Nityahapani/constance.git
cd constance
pip install -e ".[dev]"

constance validate-laws --laws-dir laws --data-dir data
constance spatial --csv data/eu_hicp.csv --target hicp_all --predictors hicp_energy,hicp_core --entity-col geo --time-col year
constance revisions --csv data/rtdsm_vintages.csv --first gdp_qoq_first --final gdp_qoq_final --target-first cons_qoq_first --preds-first gdp_qoq_first --target-final cons_qoq_final --preds-final gdp_qoq_final
constance compare-forecasts --csv data/rtdsm_vintages.csv --target gdp_qoq_final --pred-a gdp_qoq_first --pred-b lag_gdp_qoq_final
constance granger --csv data/india_monthly.csv --vars repo_rate,cpi_general_infl,cpi_food_infl --time-col time_index
constance coint --csv data/india_monthly.csv --y cpi_general_infl --x cpi_food_infl
constance case-studies --data-dir data
constance leaderboard --data-dir data
constance bench --n-per-env 120
constance atlas --include-all --laws-dir laws --data-dir data --out docs/index.html --json-out docs/results.json
constance report --results docs/results.json --out docs/RESEARCH_BRIEF.md
python experiments/reproduce_report.py
pytest -v
```

Refresh all 15 snapshots from public endpoints (install `.[rtdsm]` for Philadelphia Fed Excel parsing):

```bash
constance fetch --dataset all --data-dir data
```

## Releases

Every `v*` tag triggers `.github/workflows/release.yml`, which validates all law specs, runs pytest, builds the wheel and sdist (`python -m build`), and attaches `dist/*`, `docs/index.html`, `docs/RESEARCH_BRIEF.md`, and `docs/tables.tex` to the GitHub Release.

| Release | Highlights |
| --- | --- |
| `v1.1.0` | Full CLI/atlas/brief wiring (13 tabs, 7 CLI cmds), Pesaran CCE, Sun–Abraham, HonestDiD, `icp_robust`, `revisions.py`, RTDSM/BIS DSR/EU HICP (15 datasets), **67 laws**, 14-task OOD leaderboard with DM/CIs/calibration |
| `v1.0.0` | Stable release, PEP 561 `py.typed`, `python -m constance`, `--version`, SPDX metadata |
| `v0.9.0` | `spatial.py`, `forecast.py`, 40 laws, automated release workflow |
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
- `panel.py` — `fit_panel_fe` (entity/time/twoway CGM/Driscoll-Kraay SEs), `fit_cce` (Pesaran 2006), `wild_cluster_bootstrap`, `fit_2sls`
- `spatial.py` — `pesaran_cd_test`, `collinearity_diagnostics`, `build_group_leaveout_mean`
- `did.py` — `event_study`, `callaway_santanna`, `sun_abraham`, `honest_did_bounds`
- `revisions.py` — `revision_summary`, `revision_audit`, `compare_snapshots`
- `synth.py` / `coint.py` / `causality.py` — `synthetic_control`, `adf_test`, `engle_granger_coint`, `granger_test`, `granger_network`, `invariant_pc_skeleton`
- `regimes.py` / `quantile.py` / `robustness.py` — `bai_perron_breaks`, `local_projections`, `state_dependent_lp`, `fit_quantile`, `quantile_invariance_profile`, `benjamini_hochberg`, `holm_bonferroni`, `jackknife_env_sensitivity`, `spec_curve`
- `invariance.py` / `invariant_ml.py` — `icp`, `icp_robust`, `nonlinear_icp`, `anchor_regression`, `select_anchor_gamma`, `audit_law`, `fit_irm_linear`, `fit_group_dro_linear`
- `conformal.py` / `forecast.py` — `split_conformal_interval`, `env_weighted_conformal_interval`, `conformal_coverage_report`, `diebold_mariano_test`, `conformal_calibration_curve`
- `autolaw.py` / `phase.py` / `counterfactual.py` — `discover_laws`, `phase_diagram`, `rolling_slope`, `simulate_shift`
- `case_studies.py` / `bench.py` / `report.py` / `atlas.py` / `cli.py` / `__main__.py` — empirical policy suite, 12-world + 14-task benchmarks, brief generator, 13-tab static atlas, CLI entrypoint
- `data.py` / `laws.py` / `types.py` / `py.typed` — 15 keyless loaders, YAML law validation, shared result types, PEP 561 marker

## License

MIT — 2026 Nitya Hapani.
