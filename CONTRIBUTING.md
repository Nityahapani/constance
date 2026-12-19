# Contributing

`constance` keeps all datasets keyless, all tests CPU-only, and every claim reproducible from checked-in code and snapshots.

## Adding a law specification

1. Create a YAML file in `laws/<law_id>.yaml`:

```yaml
id: my_law
name: Short readable title
dataset: world_panel # world_panel | india_states | india_rebase_gva | us_counties | eu_nuts3 | bis_policy_rates | india_monthly
target: inflation
predictors:
  - excess_money_growth
env_col: period
time_col: year
filters:
  inflation: [-10, 80]
phase_col: gdp_growth
shock:
  excess_money_growth: 2.0
```

2. Validate schemas against the bundled data snapshots:

```bash
constance validate-laws --laws-dir laws --data-dir data
```

3. Run tests and rebuild the atlas:

```bash
pytest -v
constance atlas --include-all --out docs/index.html --json-out docs/results.json
python experiments/reproduce_report.py
```

## Adding a dataset

- Only use public, keyless endpoints with no signup requirements.
- Document the endpoint URL and column definitions in `docs/methodology.md`.
- Keep committed CSV snapshots compact (under ~10 MB per file).
- Add a loader test in `tests/test_data.py`.

## Style notes

- Write plain, direct names and descriptions.
- Keep comments focused on non-obvious mathematical or API constraints.
- Ensure `pytest -v` passes before committing.
