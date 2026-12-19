# Changelog

## 0.6.0 (2026-12-19)

- Added 5 keyless datasets (`bis_credit_gap`, `bis_long_cpi`, `bis_eer_panel`, `owid_co2_panel`, `us_county_income`) and 8 World Bank indicators (12 datasets, 148,063 rows total).
- Expanded law library from 19 to 35 validated YAML specs covering monetary rules, credit booms, exchange-rate passthrough, 55-year inflation persistence, Environmental Kuznets Curve, 57-year US county convergence, development curves, and Indian CPI/GSDP/rebase panels.
- Expanded `LucasBench` Track A to 12 synthetic worlds across 9 estimators (adding `irm_linear` and `group_dro`) and Track C to 10 real-data zero-shot OOD transfer tasks across 8 estimators.
- Added `run_real_diagnostics_suite` (Jorda Local Projections IRFs, state-dependent AE vs EM ERPT, Bai-Perron multi-break timelines, quantile tail-invariance profiles, specification curves, and BH/Holm multiple-testing corrections).
- Upgraded single-file interactive atlas (`docs/index.html`) to 9 tabs with IRF fan SVGs, quantile curves, specification curves, theme toggle, and client-side CSV/JSON export.
- Added `CITATION.cff`, `examples/quickstart.py`, and standalone SVG figure exports in `experiments/reproduce_report.py`.

## 0.4.0 (2026-12-19)

- Added `did.py` (two-way FE event study and Callaway-Sant'Anna staggered ATT).
- Added `regimes.py` (Bai-Perron DP multi-break detection, Jorda local projections, state-dependent LP).
- Added `quantile.py` (HiGHS LP quantile regression and tail-invariance profiles).
- Added `robustness.py` (Benjamini-Hochberg FDR, Holm-Bonferroni, jackknife sensitivity, specification curve).
- Added `invariant_ml.py` (linear IRMv1 and Group DRO).

## 0.3.0 (2026-12-19)

- Added `panel.py`, `nonlinear_icp`, `select_anchor_gamma`, `bis_policy_rates`, `india_monthly`, AutoLaw hinge/time/unit/bootstrap upgrades, `validate-laws`, and real-data OOD leaderboard.

## 0.2.0 (2026-12-19)

- Added `phase.py`, `counterfactual.py`, `us_counties`, `eu_nuts3`, and `india_rebase_gva` (11 laws).

## 0.1.0 (2026-12-19)

- Initial release with OLS/HAC, Chow/Sup-Wald, ICP, Anchor Regression, conformal intervals, AutoLaw, 6 synthetic worlds, `world_panel`, `india_states`, CLI, and static atlas.
