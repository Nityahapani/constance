# constance

Tests whether macroeconomic relationships stay constant across countries, sub-national regions, policy regimes, and statistical base-year shifts.

## Install

Requires Python 3.11+. Runs on CPU with no API keys or paid accounts.

```bash
git clone https://github.com/Nityahapani/constance.git
cd constance
pip install -e ".[dev]"
```

## Modules

- `constance.ols`: SVD/QR OLS with `ols`, `hc1`, `hc3`, and Newey-West (`hac`) covariance, Chow break test, and Sup-Wald test with Andrews (1993) Brownian bridge null draws over unique time boundaries.
- `constance.invariance`: Invariant Causal Prediction (Peters, Buhlmann & Meinshausen 2016, Method II) with optional `demean_env=True` for level shifts, Anchor Regression (`gamma` sweep toward 2SLS), multivariate slope heterogeneity Wald test, leave-one-environment-out transfer R², and `audit_law()`.
- `constance.phase`: Continuous regime-binning breakdown tables (`phase_diagram`) and rolling-window slope trajectories (`rolling_slope`).
- `constance.counterfactual`: `simulate_shift()` compares pooled OLS, Anchor Regression, and optional ICP subset predictions under predictor shocks with environment-weighted conformal intervals and sign-disagreement flags.
- `constance.autolaw`: Sparse subset search over raw features, optional logs, interactions, and bounded ratios using leave-one-environment-out MSE, worst-environment excess MSE, and cross-environment slope dispersion, plus Pareto frontier and scale-invariance check.
- `constance.conformal`: Split and environment-weighted conformal prediction intervals with group coverage reporting.
- `constance.data`: Keyless fetchers for:
  - `world_panel.csv` — World Bank bulk indicator CSVs (12,152 rows, 217 countries, 1970–2025)
  - `us_counties.csv` — US BEA `CAGDP1.zip` (43,590 rows, 3,124 counties, 2012–2025)
  - `eu_nuts3.csv` — Eurostat `nama_10r_3gdp` (16,598 rows, 1,343 NUTS-3 regions, 2012–2024)
  - `india_states.csv` — MoSPI eSankhyiki state GSDP (`indicator_code=23`, base `2011-12`) + NASA POWER monthly rainfall/temperature (420 rows, 30 states/UTs, FY 2011–12 to 2024–25)
  - `india_rebase_gva.csv` — MoSPI National Accounts industry GVA (`indicator_code=1`) across base years `2011-12` and `2022-23` (159 rows, FY 2017–18 to 2025–26)
- `constance.bench`: Six synthetic structural worlds with known ground truth and holdout-environment model comparison.
- `constance.atlas`: Static single-file HTML atlas (`docs/index.html`) with inline SVG forest plots, phase strips, counterfactual comparisons, and benchmark tables.

## Quick start

```python
from constance import audit_law, phase_diagram, simulate_shift
from constance.data import load_world_panel

df = load_world_panel()
df = df[df["gdp_growth"].between(-25, 25) & df["d_unemployment"].between(-10, 10)]

audit = audit_law(df, target="d_unemployment", predictors=["gdp_growth"], env_col="income_group", time_col="year", expected_signs={"gdp_growth": -1})
phases = phase_diagram(df, target="d_unemployment", predictor="gdp_growth", regime_col="log_gdp_pc", n_bins=5)
shock = simulate_shift(df, target="d_unemployment", predictors=["gdp_growth"], env_col="income_group", shocks={"gdp_growth": -2.0})
```

CLI commands:

```bash
constance fetch --dataset all --data-dir data
constance audit --csv data/world_panel.csv --target inflation --predictors excess_money_growth --env-col income_group --time-col year
constance phase --csv data/us_counties.csv --target real_gdp_growth --predictor lag_log_real_gdp --regime-col lag_log_real_gdp --controls lag_gdp_growth --bins 5
constance simulate --csv data/india_rebase_gva.csv --target gva_growth --predictors lag_gva_growth --env-col base_regime --shock lag_gva_growth=2.0
constance discover --csv data/india_states.csv --target gsdp_growth --predictors lag_gsdp_growth,monsoon_rain_anom_pct,temp_anom_c --env-col zone --holdout South
constance bench --out docs/bench.json
constance atlas --laws-dir laws --data-dir data --out docs/index.html --json-out docs/results.json --include-bench
```

## Snapshot audit results (fetched 2026-12-19)

| law | dataset | verdict | score | n | envs | loeo r2 | het p | sup-wald break | icp |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `phillips_curve` | `world_panel` | conditional | 0.57 | 5409 | 3 | +0.461 | 0.0822 | 2012 (p=0.0002) | rejected |
| `quantity_theory` | `world_panel` | conditional | 0.40 | 6559 | 4 | +0.252 | 0.0000 | 1999 (p=0.0002) | rejected |
| `india_state_convergence` | `india_states` | spurious | 0.34 | 360 | 4 | -0.023 | 0.8366 | 2021 (p=0.0002) | ambiguous |
| `india_rebase_gva` | `india_rebase_gva` | spurious | 0.33 | 99 | 2 | -0.019 | 0.5503 | 2021 (p=0.0002) | rejected |
| `okun_law` | `world_panel` | fragile | 0.25 | 6079 | 4 | -0.106 | 0.0000 | 2014 (p=0.0002) | rejected |
| `fisher_effect` | `world_panel` | fragile | 0.25 | 4321 | 7 | -0.182 | 0.0000 | 2006 (p=0.0002) | rejected |
| `solow_convergence` | `world_panel` | fragile | 0.18 | 7829 | 4 | +0.033 | 0.0000 | 1995 (p=0.0002) | rejected |
| `eu_nuts3_convergence` | `eu_nuts3` | spurious | 0.15 | 13246 | 5 | -0.069 | 0.0000 | 2021 (p=0.0002) | rejected |
| `india_monsoon_gsdp` | `india_states` | spurious | 0.14 | 360 | 4 | -0.007 | 0.0003 | 2021 (p=0.0005) | ambiguous |
| `wagner_law` | `world_panel` | spurious | 0.01 | 7670 | 4 | +0.018 | 0.0000 | 2019 (p=0.0002) | rejected |
| `us_county_convergence` | `us_counties` | spurious | 0.00 | 35946 | 8 | -0.004 | 0.0000 | 2021 (p=0.0002) | rejected |

Notes from the phase tables in `docs/index.html`:
- Okun's law (`d_unemployment ~ gdp_growth`) stays negative across income groups, shrinking from `-0.129` (High income) to `-0.009` (Low income).
- Across US counties (`us_counties`), smaller counties show negative initial-GDP slopes (`-0.146`, `-0.088`), while the upper three quintiles turn positive (`+0.289`, `+0.182`, `+0.254`).
- All four convergence/rebase panels (`us_counties`, `eu_nuts3`, `india_states`, `india_rebase_gva`) locate their Sup-Wald break at `2021`.

## Counterfactual shocks (`gamma=5`, 90% conformal)

| law | shock | ols delta | anchor delta | anchor 90% interval | sign flip |
| --- | --- | ---: | ---: | --- | --- |
| `eu_nuts3_convergence` | `lag_gdp_pc_growth-3` | -0.515 | -0.952 | [-7.79, 14.04] | no |
| `fisher_effect` | `inflation+3` | +1.925 | +2.303 | [3.65, 28.58] | no |
| `india_monsoon_gsdp` | `monsoon_rain_anom_pct-20` | -0.147 | -0.191 | [-1.36, 13.41] | no |
| `india_rebase_gva` | `lag_gva_growth+2` | -0.177 | +0.069 | [-2.90, 13.66] | yes |
| `india_state_convergence` | `lag_gsdp_growth-3` | -0.212 | -0.246 | [-2.26, 14.20] | no |
| `okun_law` | `gdp_growth-2` | +0.141 | +0.128 | [-1.58, 1.77] | no |
| `phillips_curve` | `unemployment+2` | -0.012 | -0.020 | [-0.65, 12.45] | no |
| `quantity_theory` | `excess_money_growth+5` | +1.924 | +2.026 | [-3.70, 24.55] | no |
| `us_county_convergence` | `lag_gdp_growth-3` | +0.136 | +0.093 | [-9.00, 11.70] | no |
| `wagner_law` | `gdp_pc_growth+2` | -0.123 | -0.117 | [-2.59, 2.37] | no |

## Synthetic benchmark (`seed=42`, `n_per_env=120`)

| world | expected | audit | score | icp status | icp set |
| --- | --- | --- | ---: | --- | --- |
| `nk_phillips_taylor` | conditional | conditional | 0.65 | identified | `['lag_inflation', 'output_gap', 'supply_cost']` |
| `spurious_confounded` | spurious | spurious | 0.30 | rejected | `None` |
| `mechanism_break` | spurious | spurious | 0.20 | ambiguous | `[]` |
| `euler_consumption` | invariant | invariant | 0.94 | identified | `['real_rate', 'income_growth']` |
| `rebase_jump` | invariant | invariant | 0.95 | identified | `['x']` |
| `unidentifiable_control` | unidentified | unidentified | 0.88 | ambiguous | `[]` |

## Adding a law

Drop a YAML file in `laws/` (`id`, `title`, `dataset`, `target`, `predictors`, `env_col`, optional `time_col`, `expected_signs`, `icp_demean`, `phase_col`, `phase_bins`, `shock`, `filters`), then rebuild:

```bash
constance atlas --laws-dir laws --data-dir data --out docs/index.html --json-out docs/results.json --include-bench
```

## Tests

```bash
pytest -v
```

## License

MIT
