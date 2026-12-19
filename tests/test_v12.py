"""v1.2.0 feature and regression tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from constance.api import audit_formula, format_records, parse_formula
from constance.bench import run_real_discovery_suite, run_real_transfer_benchmark
from constance.cli import main as cli_main
from constance.laws import load_law_dir, validate_law_dir
from constance.panel import fit_ccemg
from constance.structural import hamilton_filter, hp_filter, markov_regime_switch_2state

ROOT = Path(__file__).resolve().parents[1]


def test_parse_formula_and_audit_formula() -> None:
    y, preds, env = parse_formula("inflation ~ d_unemp + lag_inflation | period")
    assert y == "inflation"
    assert preds == ["d_unemp", "lag_inflation"]
    assert env == "period"

    rng = np.random.default_rng(5)
    df = pd.DataFrame(
        {
            "y": rng.normal(size=120),
            "x1": rng.normal(size=120),
            "x2": rng.normal(size=120),
            "env": np.repeat(["A", "B", "C"], 40),
        }
    )
    df["y"] = 1.5 * df["x1"] + rng.normal(0.0, 0.3, size=120)
    res = audit_formula(df, "y ~ x1 + x2 | env")
    assert res.verdict in {"invariant", "conditional", "fragile", "spurious", "unidentified"}
    assert res.n_obs == 120


def test_format_records_all_modes() -> None:
    rows = [{"law": "okun", "score": 0.75, "n": 100}, {"law": "taylor", "score": 0.86, "n": 200}]
    for fmt in ("json", "csv", "md", "latex", "table"):
        out = format_records(rows, fmt=fmt)
        assert "okun" in out and "taylor" in out
    assert json.loads(format_records(rows, fmt="json"))[0]["law"] == "okun"
    assert "\\begin{tabular}" in format_records(rows, fmt="latex")
    assert "| law |" in format_records(rows, fmt="md")


def test_markov_regime_switch_2state_recovers_means() -> None:
    rng = np.random.default_rng(2026)
    s = np.concatenate([rng.normal(1.0, 0.4, 50), rng.normal(7.0, 0.6, 40), rng.normal(1.2, 0.4, 50)])
    out = markov_regime_switch_2state(s, max_iter=80)
    assert abs(out["means"][0] - 1.1) < 0.6
    assert abs(out["means"][1] - 7.0) < 0.8
    assert 0.1 < out["regime_share_high"] < 0.5
    assert len(out["smoothed_prob_high"]) == len(s)
    assert np.isfinite(out["bic"])


def test_structural_filters_on_rtdsm() -> None:
    df = pd.read_csv(ROOT / "data" / "rtdsm_vintages.csv")
    s = df["defl_qoq_final"].dropna().to_numpy(dtype=float)
    hp = hp_filter(s, lamb=1600.0)
    ham = hamilton_filter(s, h=8, p=4)
    assert len(hp["cycle"]) == len(s)
    assert len(ham["cycle"]) == len(s) - 8 - 4 + 1
    assert np.isfinite(hp["cycle_std"]) and hp["cycle_std"] > 0


def test_laws_80_plus_all_valid() -> None:
    specs = load_law_dir(ROOT / "laws")
    assert len(specs) >= 80
    errs = validate_law_dir(ROOT / "laws", data_dir=ROOT / "data")
    assert errs == []


def test_task_balanced_leaderboard_and_8_autolaw() -> None:
    lb = run_real_transfer_benchmark(ROOT / "data")
    assert lb["test_weighting"] == "equal_task_macro"
    assert len(lb["tasks"]) >= 14
    for row in lb["summary"]:
        assert "wilcoxon_p_vs_ols" in row
        assert "dm_wtl_vs_ols" in row
        assert "/" in str(row["dm_wtl_vs_ols"])
    disc = run_real_discovery_suite(ROOT / "data")
    assert len(disc) == 8


def test_cli_drift_filter_and_formula(tmp_path: Path, capsys) -> None:
    old_d = tmp_path / "old"
    new_d = tmp_path / "new"
    old_d.mkdir()
    new_d.mkdir()
    df1 = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
    df2 = pd.DataFrame({"a": [1.0, 2.5], "b": [3.0, 4.0]})
    df1.to_csv(old_d / "sample.csv", index=False)
    df2.to_csv(new_d / "sample.csv", index=False)
    assert cli_main(["drift", "--old-dir", str(old_d), "--new-dir", str(new_d)]) == 0
    drift_out = json.loads(capsys.readouterr().out)
    assert "sample.csv" in drift_out

    assert cli_main(["filter", "--csv", str(ROOT / "data" / "rtdsm_vintages.csv"), "--col", "defl_qoq_final", "--method", "hp"]) == 0
    flt_out = json.loads(capsys.readouterr().out)
    assert "cycle_std" in flt_out

    assert cli_main([
        "formula",
        "--csv", str(ROOT / "data" / "india_monthly.csv"),
        "--formula", "cpi_general_infl ~ lag_cpi_general_infl + cpi_food_infl | regime",
        "--format", "md",
    ]) == 0
    md_out = capsys.readouterr().out
    assert "| name |" in md_out


def test_ccemg_smoke_on_world_panel() -> None:
    df = pd.read_csv(ROOT / "data" / "world_panel.csv")
    res = fit_ccemg(df, target="gdp_pc_growth", predictors=["investment_gdp"], entity_col="iso3", time_col="year")
    assert res["n_entities"] >= 50
    assert np.isfinite(res["coef"][0])
    assert np.isfinite(res["se"][0])
