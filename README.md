# constance

Cross-environment invariance audits, structural break detection, invariant equation discovery, and out-of-distribution transfer benchmarks for macroeconomic relationships.

Everything runs on CPU with Python >= 3.11 and uses public, keyless datasets (no API keys, no account signups, no paid services).

## Key findings from the bundled snapshots

- **Monetary reaction rules transfer best across regimes.** `india_taylor_rule` (RBI repo rate, monthly `2013-01` to `2025-12`) scores `0.82` (`loeo_r2 = +0.921`, `het_p = 0.1624`, `icp = identified`) and flags a `sup_wald` break at `2022.33` (May 2022, when the RBI began its tightening cycle with an unscheduled 40 bps hike). Across 41 central banks (`bis_policy_rates`), `taylor_rule_eras` scores `0.75` (`loeo_r2 = +0.841`) with a break at `2008`.
- **Two laws flip sign under Anchor regularization.** `india_rebase_gva` (`2011-12` vs `2022-23` base years) moves from `-0.177` (pooled OLS) to `+0.069` (Anchor, `gamma=5`). `india_phillips_monthly` moves from `-0.005` to `+0.088`.
- **Linear regularized models beat gradient-boosted trees on real macro shift tasks.** Averaged across 6 zero-shot transfer benchmarks (including `2020-2025` holdouts and `AE -> EM` central banks), `ridge` reaches mean OOD `R² = 0.3925` (`RMSE = 3.9188`, 90% conformal coverage `0.869`) vs `hist_gbm` at `R² = 0.1906` (`RMSE = 4.2257`, coverage `0.772`).
- **AutoLaw recovers interpretable structure without being told weights or thresholds.**
  - On `global_inflation` (held-out `2020-2025`), it discovers `1.67 + 0.5594*(lag_inflation) + 0.1593*(hinge(excess_money_growth - 7.81))` (`holdout R² = +0.526`, `RMSE = 4.521`).
  - On `india_headline_cpi` (held-out `post_2020_2025`), it recovers `0.1923 + 0.4665*(cpi_food_infl) + 0.3938*(cpi_misc_infl) + 0.1755*(cpi_fuel_infl)` (`holdout R² = +0.810`, `RMSE = 0.753`).

## Bundled datasets (`data/`)

| Dataset | Rows | Scope | Source |
| --- | ---: | --- | --- |
| `world_panel.csv` | 12,544 | 217 economies, 17 indicators, 1960–2025 | World Bank Open Data bulk CSV ZIP |
| `bis_policy_rates.csv` | 1,076 | 41 central banks joined with WB inflation and GDP | BIS SDMX v2 `WS_CBPOL` + World Bank |
| `india_monthly.csv` | 156 | Monthly CPI, IIP, and RBI repo rate (`2013-01` to `2025-12`) | MoSPI eSankhyiki + BIS `M.IN` |
| `india_states.csv` | 420 | State GSDP and monsoon/temperature anomalies | MoSPI eSankhyiki NAS + NASA POWER |
| `india_rebase_gva.csv` | 159 | Sectoral GVA across `2011-12` and `2022-23` base years | MoSPI eSankhyiki NAS |
| `us_counties.csv` | 43,590 | Real county GDP panel | US BEA `CAGDP1.zip` |
| `eu_nuts3.csv` | 16,598 | NUTS-3 regional GDP panel | Eurostat `nama_10r_3gdp` |

## 19-law audit summary

| Law | Dataset | Verdict | Score | n | LOEO R² | Het p | Break | ICP |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `india_taylor_rule` | `india_monthly` | conditional | 0.82 | 144 | +0.921 | 0.1624 | 2022.33 | identified |
| `taylor_rule_eras` | `bis_policy_rates` | conditional | 0.75 | 919 | +0.841 | 0.3785 | 2008 | rejected |
| `phillips_curve` | `world_panel` | conditional | 0.68 | 5,503 | +0.472 | 0.1432 | 2012 | rejected |
| `taylor_rule_global` | `bis_policy_rates` | conditional | 0.55 | 919 | +0.818 | 0.0000 | 2008 | rejected |
| `india_food_passthrough` | `india_monthly` | conditional | 0.55 | 142 | +0.750 | 0.0000 | 2018.75 | rejected |
| `quantity_theory` | `world_panel` | conditional | 0.41 | 6,682 | +0.262 | 0.0000 | 1999 | rejected |
| `india_state_convergence` | `india_states` | spurious | 0.34 | 360 | -0.023 | 0.8366 | 2021 | ambiguous |
| `india_rebase_gva` | `india_rebase_gva` | spurious | 0.33 | 99 | -0.019 | 0.5503 | 2021 | rejected |
| `feldstein_horioka` | `world_panel` | conditional | 0.30 | 7,928 | +0.079 | 0.0000 | 1997 | rejected |
| `balassa_samuelson` | `world_panel` | fragile | 0.25 | 9,048 | -1.189 | 0.0000 | 2018 | rejected |
| `fisher_effect` | `world_panel` | fragile | 0.25 | 4,410 | -0.193 | 0.0000 | 2008 | rejected |
| `okun_law` | `world_panel` | fragile | 0.25 | 6,209 | -0.113 | 0.0000 | 2014 | rejected |
| `solow_convergence` | `world_panel` | fragile | 0.17 | 7,973 | +0.030 | 0.0000 | 1995 | rejected |
| `eu_nuts3_convergence` | `eu_nuts3` | spurious | 0.15 | 13,246 | -0.069 | 0.0000 | 2021 | rejected |
| `india_monsoon_gsdp` | `india_states` | spurious | 0.14 | 360 | -0.007 | 0.0003 | 2021 | ambiguous |
| `debt_growth` | `world_panel` | spurious | 0.13 | 1,554 | -0.057 | 0.0011 | 2008 | rejected |
| `india_phillips_monthly` | `india_monthly` | spurious | 0.08 | 138 | -0.402 | 0.0000 | 2018.25 | rejected |
| `wagner_law` | `world_panel` | spurious | 0.01 | 7,814 | +0.018 | 0.0000 | 2019 | rejected |
| `us_county_convergence` | `us_counties` | spurious | 0.00 | 35,946 | -0.004 | 0.0000 | 2021 | rejected |

## Real-data zero-shot OOD leaderboard (6 tasks)

| Model | Mean OOD RMSE | Mean OOD R² | Mean 90% Cov. |
| --- | ---: | ---: | ---: |
| `ridge` | 3.9188 | +0.3925 | 0.869 |
| `pooled_ols` | 3.9191 | +0.3925 | 0.874 |
| `autolaw` | 3.9193 | +0.3925 | 0.874 |
| `fixed_effects` | 3.9193 | +0.3923 | 0.874 |
| `anchor_cv` | 3.9193 | +0.3923 | 0.874 |
| `hist_gbm` | 4.2257 | +0.1906 | 0.772 |

## Synthetic benchmark (10 worlds, `seed=42`, `n_per_env=120`)

All 10 worlds match their expected verdicts (`invariant`, `conditional`, `fragile`, `spurious`, `unidentified`), including `nonlinear_threshold` (where degree-4 `nonlinear_icp` recovers `['x']`) and `policy_feedback_reverse` (where linear ICP drops the feedback proxy and keeps `['exog']`).

| Model | Mean OOD RMSE | Mean OOD R² | Mean Parent F1 |
| --- | ---: | ---: | ---: |
| `pooled_ols` | 1.4548 | -1.1490 | 0.814 |
| `ridge` | 1.4549 | -1.1490 | 0.814 |
| `anchor_cv` | 1.4559 | -1.1316 | 0.814 |
| `fixed_effects` | 1.4582 | -1.1318 | 0.814 |
| `autolaw` | 1.4711 | -1.2141 | 0.778 |
| `hist_gbm` | 1.4916 | -1.2236 | 0.814 |
| `icp_ols` | 2.0006 | -1.9702 | 0.333 |

## Install and CLI

```bash
pip install -e ".[dev]"

constance validate-laws --laws-dir laws --data-dir data
constance audit --law laws/india_taylor_rule.yaml --data-dir data
constance discover --dataset world_panel --target inflation --predictors lag_inflation excess_money_growth gdp_growth --env-col period --hinges
constance leaderboard --data-dir data
constance bench --n-per-env 120
constance atlas --include-all --laws-dir laws --data-dir data --out docs/index.html --json-out docs/results.json
python experiments/reproduce_report.py
pytest -v
```

Refresh bundled panels from live APIs:

```bash
constance fetch --dataset all --data-dir data
```

## Python API

Key modules under `src/constance/`:

- `ols.py` — `fit_ols` (`hc1`/`hc3`/`hac`), `chow_test`, `sup_wald_test`
- `panel.py` — `fit_panel_fe` (one-way/two-way FE; entity/time/twoway/Driscoll-Kraay SEs), `wild_cluster_bootstrap`, `fit_2sls`
- `invariance.py` — `icp`, `nonlinear_icp`, `anchor_regression`, `select_anchor_gamma`, `audit_law`
- `conformal.py` — `split_conformal_interval`, `env_weighted_conformal_interval`, `conformal_coverage_report`
- `autolaw.py` — `discover_laws`, `add_time_transforms`, `check_scale_invariance`, `check_unit_tags`
- `phase.py` — `phase_diagram`, `rolling_slope`
- `counterfactual.py` — `simulate_shift`
- `bench.py` — `run_synthetic_benchmark`, `run_real_transfer_benchmark`, `run_real_discovery_suite`

## Documentation

- Interactive single-file atlas: `docs/index.html` (no CDN dependencies; includes tabs, search/filter/sort, forest plots, Anchor gamma paths, rolling slope curves, and an interactive shock slider)
- Methodology and data sources: `docs/methodology.md`
- LaTeX report tables: `docs/tables.tex` (generated by `experiments/reproduce_report.py`)
- Contributing guide: `CONTRIBUTING.md`

## License

MIT — 2026 Nitya Hapani.
