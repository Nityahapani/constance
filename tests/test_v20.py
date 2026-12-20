"""Tests for constance v2.0.0 Phases 1–3 (Data/Manifest, Flagship Econometrics, LucasBench v2, Static API, CLI)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import constance
from constance.autolaw import discover_sindy_dynamics
from constance.causality import pcmci_invariant
from constance.cli import main
from constance.conformal import adaptive_conformal_intervals
from constance.data import (
    load_bis_property_prices,
    load_bis_total_credit,
    load_jst_macrohistory,
    load_wb_commodities,
)
from constance.lucasbench_v2 import make_lucasbench_v2_worlds, score_submission
from constance.manifest import build_manifest, verify_manifest
from constance.panel_causal import dml_cate, honest_did_flci, synthetic_did, system_gmm_ab
from constance.statespace import dynamic_factor_nowcast, tvp_regression
from constance.static_api import write_static_api
from constance.svar import bvar_minnesota, svar_cholesky, svar_proxy, svar_sign_restricted


def test_phase1_loaders_and_manifest(tmp_path: Path) -> None:
    jst = load_jst_macrohistory("data/jst_macrohistory.csv")
    assert len(jst) > 2500 and {"iso", "year", "inflation", "gdp_growth", "era"}.issubset(jst.columns)
    spp = load_bis_property_prices("data/bis_property_prices.csv")
    assert len(spp) > 8000 and {"bis_area", "econ_group", "real_hpp_yoy"}.issubset(spp.columns)
    tc = load_bis_total_credit("data/bis_total_credit.csv")
    assert len(tc) > 8000 and {"bis_area", "econ_group", "total_credit_gdp"}.issubset(tc.columns)
    wb = load_wb_commodities("data/wb_commodities_monthly.csv")
    assert len(wb) > 700 and {"time_index", "energy_yoy", "food_yoy"}.issubset(wb.columns)

    assert verify_manifest("data", "data/manifest.json") == []
    mini = tmp_path / "mini"
    mini.mkdir()
    (mini / "sample.csv").write_text("a,b\n1,2\n3,4\n", encoding="utf-8")
    m = build_manifest(mini, mini / "manifest.json")
    assert m["dataset_count"] == 1 and m["total_rows"] == 2
    assert verify_manifest(mini, mini / "manifest.json") == []
    (mini / "sample.csv").write_text("a,b\n1,99\n3,4\n", encoding="utf-8")
    assert verify_manifest(mini, mini / "manifest.json") != []


def test_svar_sign_proxy_bvar() -> None:
    rng = np.random.default_rng(7)
    T = 180
    Y = np.zeros((T, 3))
    z = rng.normal(size=T)
    for t in range(1, T):
        e = rng.normal(scale=0.5, size=3)
        e[0] += 0.9 * z[t]
        Y[t] = np.array([[0.5, -0.1, 0.0], [0.1, 0.4, 0.05], [-0.2, 0.1, 0.6]]) @ Y[t - 1] + e

    sc = svar_cholesky(Y, p=2, names=["r", "pi", "y"], horizon=8, n_boot=30, seed=7)
    assert sc["stable"] and len(sc["irf"]) == 9 and len(sc["fevd"]) == 9

    ss = svar_sign_restricted(Y, sign_rules={(0, 0, 0): 1}, p=1, names=["r", "pi", "y"], horizon=6, n_draws=100, shock_idx=0, seed=7)
    assert ss["n_accepted"] > 0 and 0.0 < ss["acceptance_rate"] <= 1.0

    sp = svar_proxy(Y, z, shock_idx=0, p=1, names=["r", "pi", "y"], horizon=6)
    assert sp["first_stage_f"] > 10.0 and not sp["weak_iv_warning"] and len(sp["irf"]) == 7

    bv = bvar_minnesota(Y, p=2, names=["r", "pi", "y"], lam1=0.2, horizon=6)
    assert bv["stable"] and len(bv["irf"]) == 7 and len(bv["in_sample_rmse"]) == 3


def test_tvp_and_dfm() -> None:
    rng = np.random.default_rng(11)
    T = 140
    x = rng.normal(size=T)
    beta_true = np.linspace(0.2, 1.4, T)
    y = 0.5 + beta_true * x + rng.normal(scale=0.3, size=T)
    tv = tvp_regression(x[:, None], y, names=["x"])
    assert tv["lr_vs_const"] >= 0.0
    assert tv["time_varying_preferred"] is True
    assert tv["beta_end"]["x"] > tv["beta_start"]["x"] + 0.5

    f_true = np.zeros(T)
    for t in range(1, T):
        f_true[t] = 0.7 * f_true[t - 1] + rng.normal(scale=0.6)
    df = pd.DataFrame({
        "t": np.arange(T),
        "f1": f_true + rng.normal(scale=0.2, size=T),
        "f2": 0.9 * f_true + rng.normal(scale=0.2, size=T),
        "f3": -0.8 * f_true + rng.normal(scale=0.2, size=T),
        "y": 1.5 * f_true + rng.normal(scale=0.2, size=T),
    })
    df.loc[[5, 25, 139], "f2"] = np.nan
    res = dynamic_factor_nowcast(df, "y", ["f1", "f2", "f3"], "t", n_factors=1)
    assert res["oos_r2_dfm"] > 0.7 and res["missing_share"] > 0.0


def test_panel_causal_estimators() -> None:
    rng = np.random.default_rng(13)
    # Synthetic DiD
    rows = []
    for u in range(24):
        treated = u < 6
        base = rng.normal(scale=0.5)
        for t in range(1, 13):
            eff = -2.0 if (treated and t >= 8) else 0.0
            rows.append({"u": f"u{u}", "t": t, "cohort": 8 if treated else 0, "y": base + 0.3 * t + eff + rng.normal(scale=0.3)})
    sd = synthetic_did(pd.DataFrame(rows), "y", "u", "t", "cohort", treat_time=8, n_placebo=30, seed=13)
    assert -3.0 < sd["att"] < -1.0 and sd["n_treated"] == 6

    # HonestDiD FLCI
    es = {"events": [
        {"k": -3, "coef": 0.05, "se": 0.2},
        {"k": -2, "coef": -0.04, "se": 0.2},
        {"k": -1, "coef": 0.0, "se": 0.0},
        {"k": 0, "coef": -1.5, "se": 0.25},
        {"k": 1, "coef": -1.7, "se": 0.25},
    ]}
    fl = honest_did_flci(es, post_horizon=-1, alpha=0.05)
    assert np.isclose(fl["point_est"], -1.6) and len(fl["bounds"]) > 0

    # Arellano-Bond GMM
    g_rows = []
    for e in range(25):
        y_prev = 0.0
        alpha_i = rng.normal(scale=0.8)
        for t in range(10):
            x = rng.normal()
            y_cur = alpha_i + 0.5 * y_prev - 0.6 * x + rng.normal(scale=0.4)
            g_rows.append({"e": f"e{e}", "t": t, "y": y_cur, "ly": y_prev, "x": x})
            y_prev = y_cur
    gm = system_gmm_ab(pd.DataFrame(g_rows), "y", ["ly", "x"], "e", "t", max_lag_iv=2)
    assert len(gm["coef"]) == 2 and gm["hansen_p"] is not None

    # DML + CATE
    N = 300
    w = rng.normal(size=(N, 2))
    mod = rng.normal(size=N)
    d = 0.5 * w[:, 0] + rng.normal(size=N)
    y = (1.2 + 0.8 * mod) * d + w[:, 0] - 0.5 * w[:, 1] + rng.normal(scale=0.5, size=N)
    dm = dml_cate(pd.DataFrame({"y": y, "d": d, "w0": w[:, 0], "w1": w[:, 1], "m": mod}), "y", "d", ["w0", "w1"], mod_col="m", n_folds=4, seed=13)
    assert 0.8 < dm["ate"] < 1.6 and dm["cate_interaction_std"] > 0.4


def test_aci_pcmci_sindy() -> None:
    rng = np.random.default_rng(19)
    cal = rng.normal(scale=0.5, size=100)
    y_st = rng.normal(scale=2.2, size=160)
    p_st = np.zeros(160)
    aci = adaptive_conformal_intervals(cal, y_st, p_st, alpha=0.10, gamma=0.05, window=60)
    assert aci["aci_coverage"] > aci["static_coverage"] + 0.2

    T = 180
    a = np.zeros(T)
    b = np.zeros(T)
    for t in range(1, T):
        a[t] = 0.5 * a[t - 1] + rng.normal(scale=0.5)
        b[t] = 0.7 * a[t - 1] + 0.3 * b[t - 1] + rng.normal(scale=0.5)
    df = pd.DataFrame({"t": np.arange(T), "env": ["e1"] * 90 + ["e2"] * 90, "a": a, "b": b})
    pc = pcmci_invariant(df, ["a", "b"], time_col="t", env_col="env", max_lag=2, alpha=0.05)
    assert any(e["source"] == "a" and e["target"] == "b" and e["lag"] == 1 and e["invariant"] for e in pc["edges"])

    si = discover_sindy_dynamics(df, ["a", "b"], env_col="env", time_col="t", max_terms=2)
    assert len(si["equations"]) == 2


def test_lucasbench_v2_and_static_api(tmp_path: Path) -> None:
    worlds = make_lucasbench_v2_worlds(seed=42, n_per_env=40)
    assert len(worlds) == 42
    sc = score_submission("submissions/example_ridge.py", seed=42, n_per_env=40)
    assert sc["n_worlds"] == 42 and np.isfinite(sc["mean_ood_rmse"])

    api_dir = tmp_path / "api_v1"
    fake_res = {
        "audits": [{"name": "law_a", "title": "Law A", "dataset": "d1", "verdict": "conditional", "invariance_score": 0.8}],
        "leaderboard": {"summary": []},
        "bench": {"summary": []},
        "diagnostics": {},
        "cases": {},
        "advanced": {"k": 1},
    }
    idx = write_static_api(fake_res, api_dir, manifest_path="data/manifest.json")
    assert idx["law_count"] == 1
    assert (api_dir / "laws" / "law_a.json").is_file()
    assert (api_dir / "advanced.json").is_file()
    assert (api_dir / "manifest.json").is_file()


def test_v20_cli_commands(tmp_path: Path, capsys) -> None:
    assert main(["manifest", "--verify", "--data-dir", "data"]) == 0
    capsys.readouterr()
    assert main(["svar", "--csv", "data/india_monthly.csv", "--vars", "cpi_general_infl,iip_general_growth,repo_rate", "--p", "2", "--boot", "20", "--horizon", "6"]) == 0
    out_sv = json.loads(capsys.readouterr().out)
    assert "irf" in out_sv and out_sv["p"] == 2

    assert main(["tvp", "--csv", "data/rtdsm_vintages.csv", "--target", "defl_qoq_final", "--predictors", "lag_defl_qoq_final,gdp_qoq_final"]) == 0
    out_tv = json.loads(capsys.readouterr().out)
    assert out_tv["lr_vs_const"] >= 0.0

    assert main(["aci", "--csv", "data/rtdsm_vintages.csv", "--target", "defl_qoq_final", "--predictors", "lag_defl_qoq_final", "--time-col", "time_index", "--window", "40"]) == 0
    out_ac = json.loads(capsys.readouterr().out)
    assert "aci_coverage" in out_ac

    sc_out = tmp_path / "score.json"
    assert main(["score-submission", "--path", "submissions/example_ridge.py", "--n-per-env", "30", "--out", str(sc_out)]) == 0
    assert json.loads(sc_out.read_text(encoding="utf-8"))["n_worlds"] == 42

    api_dir = tmp_path / "api"
    assert main(["static-api", "--results", "docs/results.json", "--out-dir", str(api_dir), "--manifest", "data/manifest.json"]) == 0
    assert (api_dir / "index.json").is_file()
    assert constance.__version__ == "2.1.0"
