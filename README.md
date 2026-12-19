# constance

Tests whether macroeconomic relationships stay constant across countries, regions, policy regimes, and statistical base-year shifts.

## Install

Requires Python 3.11+. Runs on CPU with no API keys or paid accounts.

```bash
git clone https://github.com/Nityahapani/constance.git
cd constance
pip install -e ".[dev]"
```

## What is in this base release

- `constance.ols`: SVD/QR OLS with `ols`, `hc1`, `hc3`, and Newey-West (`hac`) covariance, Chow break test, and Sup-Wald test with Andrews (1993) Brownian bridge null draws over unique time boundaries.
- `constance.invariance`: Invariant Causal Prediction (Peters, Buhlmann & Meinshausen 2016, Method II) with optional within-environment demeaning for level shifts, Anchor Regression (`gamma` sweep across `0`, `1`, and large values toward 2SLS), multivariate slope heterogeneity Wald test, leave-one-environment-out transfer R², and `audit_law()`.
- `constance.autolaw`: Sparse subset search over raw features, optional logs, interactions, and bounded ratios, scoring leave-one-environment-out MSE, worst-environment excess MSE, and cross-environment slope dispersion. Includes a Pareto frontier and scale-invariance check.
- `constance.conformal`: Split and environment-weighted conformal prediction intervals with group coverage reporting.
- `constance.data`: Keyless fetchers for World Bank bulk indicator CSVs (`world_panel.csv`, 217 countries, 1970–2025), MoSPI eSankhyiki state GSDP (`indicator_code=23`, base `2011-12`), and NASA POWER monthly precipitation and temperature (`india_states.csv`, 30 states/UTs, 2011–2024).
- `constance.bench`: Six synthetic structural worlds with known ground truth and holdout-environment model comparison.
- `constance.atlas`: Static single-file HTML report builder (`docs/index.html`) with inline SVG charts.

## Quick start

```python
from constance import audit_law, discover_laws
from constance.data import load_world_panel

df = load_world_panel()
df = df[df["gdp_growth"].between(-25, 25) & df["d_unemployment"].between(-10, 10)]

audit = audit_law(
    df,
    target="d_unemployment",
    predictors=["gdp_growth"],
    env_col="income_group",
    time_col="year",
    expected_signs={"gdp_growth": -1},
)
print(audit.verdict, audit.autonomy_score, audit.loeo_r2_mean)
```

CLI commands:

```bash
constance fetch --dataset all --data-dir data
constance audit --csv data/world_panel.csv --target inflation --predictors excess_money_growth --env-col income_group --time-col year
constance discover --csv data/india_states.csv --target gsdp_growth --predictors lag_gsdp_growth,monsoon_rain_anom_pct,temp_anom_c --env-col zone --holdout South
constance bench --out docs/bench.json
constance atlas --laws-dir laws --data-dir data --out docs/index.html --json-out docs/results.json --include-bench
```

## Current snapshot results

Bundled snapshots in `data/` were fetched on 2026-12-19 (`world_panel.csv`: 12,152 rows across 217 countries; `india_states.csv`: 420 rows across 30 states/UTs).

| law | verdict | score | n | envs | loeo r2 | het p | sup-wald break | icp |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `phillips_curve` | conditional | 0.57 | 5409 | 3 | +0.461 | 0.0822 | 2012 (p=0.0002) | rejected |
| `quantity_theory` | conditional | 0.40 | 6559 | 4 | +0.252 | 0.0000 | 1999 (p=0.0002) | rejected |
| `okun_law` | fragile | 0.25 | 6079 | 4 | -0.106 | 0.0000 | 2014 (p=0.0002) | rejected |
| `fisher_effect` | fragile | 0.25 | 4321 | 7 | -0.182 | 0.0000 | 2006 (p=0.0002) | rejected |
| `solow_convergence` | fragile | 0.18 | 7829 | 4 | +0.033 | 0.0000 | 1995 (p=0.0002) | rejected |
| `india_monsoon_gsdp` | spurious | 0.14 | 360 | 4 | -0.007 | 0.0003 | 2021 (p=0.0005) | ambiguous |

For Okun's law (`d_unemployment ~ gdp_growth`), the sign is negative in every income group, but the slope shrinks monotonically with income: `-0.129` (High income), `-0.078` (Upper middle), `-0.043` (Lower middle), and `-0.009` (Low income).

## Synthetic benchmark (`seed=42`, `n_per_env=120`)

| world | expected | audit | score | icp status | icp set |
| --- | --- | --- | ---: | --- | --- |
| `nk_phillips_taylor` | conditional | conditional | 0.65 | identified | `['lag_inflation', 'output_gap', 'supply_cost']` |
| `spurious_confounded` | spurious | spurious | 0.30 | rejected | `None` |
| `mechanism_break` | spurious | spurious | 0.20 | ambiguous | `[]` |
| `euler_consumption` | invariant | invariant | 0.94 | identified | `['real_rate', 'income_growth']` |
| `rebase_jump` | invariant | invariant | 0.95 | identified | `['x']` |
| `unidentifiable_control` | unidentified | unidentified | 0.88 | ambiguous | `[]` |

Holdout-environment comparison averaged across all six worlds:

| model | mean ood rmse | mean ood r2 | mean parent f1 |
| --- | ---: | ---: | ---: |
| `icp_ols` | 1.8415 | -2.3068 | 0.400 |
| `anchor_g5` | 1.8584 | -2.2390 | 0.865 |
| `fixed_effects` | 1.8797 | -2.3279 | 0.865 |
| `ridge` | 1.8925 | -2.3620 | 0.865 |
| `pooled_ols` | 1.8929 | -2.3623 | 0.865 |
| `autolaw` | 1.9240 | -2.4724 | 0.733 |

Note: mean OOD R² is negative across all models because `mechanism_break` flips slope sign and `rebase_jump` shifts the unobserved holdout intercept. `icp_ols` drops `policy_rate` on `nk_phillips_taylor` and `noise_ind` on `euler_consumption`, while returning an empty set when ICP rejects or abstains.

## Adding a law

Drop a YAML file in `laws/` following the existing specs (`id`, `title`, `dataset`, `target`, `predictors`, `env_col`, optional `time_col`, `expected_signs`, `filters`), then rebuild:

```bash
constance atlas --laws-dir laws --data-dir data --out docs/index.html --json-out docs/results.json --include-bench
```

## Planned next steps

- Sub-national panels via US BEA county ZIPs (`CAGDP1.zip`) and Eurostat NUTS-3 (`nama_10r_3gdp`).
- MoSPI CPI base-year comparison (`2012` vs `2024`) once the `2024` API endpoint schema is published on eSankhyiki.
- Regime-shift counterfactual helper pairing `anchor_regression` with `env_weighted_conformal_interval`.

## Tests

```bash
pytest -v
```

## License

MIT
