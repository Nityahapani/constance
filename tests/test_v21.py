"""Tests for constance v2.1.0 (UST yields, Panel Proxy-SVAR, GMM collapse, LucasBench v2 leaderboard, Atlas SVG & offline data tests)."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

import constance
from constance.atlas import (
    _svg_aci_tasks,
    _svg_anchor_curve,
    _svg_calibration,
    _svg_dfm_nowcast,
    _svg_dm_heatmap,
    _svg_event_study,
    _svg_forest,
    _svg_honest_did,
    _svg_irf,
    _svg_lb2_heatmap,
    _svg_phase,
    _svg_quantile,
    _svg_revisions,
    _svg_rolling,
    _svg_sdid_fit,
    _svg_spec_curve,
    _svg_svar_irf,
    _svg_synth_control,
    _svg_tvp_path,
    render_atlas_html,
)
from constance.data import (
    _finalize_ust_yields,
    fetch_ust_yield_curve,
    load_bis_credit_gap,
    load_bis_dsr,
    load_bis_eer_panel,
    load_bis_long_cpi,
    load_bis_policy_rates,
    load_eu_hicp,
    load_eu_nuts3,
    load_india_monthly,
    load_india_rebase_gva,
    load_india_states,
    load_owid_co2,
    load_rtdsm_vintages,
    load_us_counties,
    load_us_county_income,
    load_ust_yield_curve,
    load_world_panel,
    parse_ust_yield_csv,
)
from constance.lucasbench_v2 import run_lucasbench_v2_leaderboard, score_submission
from constance.manifest import verify_manifest
from constance.panel_causal import system_gmm_ab
from constance.static_api import write_static_api
from constance.svar import svar_proxy_panel


def test_ust_yield_parser_and_mocked_fetch(tmp_path: Path) -> None:
    sample_csv = (
        'Date,"1 Mo","3 Mo","6 Mo","1 Yr","2 Yr","3 Yr","5 Yr","7 Yr","10 Yr","20 Yr","30 Yr"\n'
        "01/03/2025,4.35,4.31,4.28,4.20,4.25,4.30,4.42,4.52,4.60,4.88,4.82\n"
        "01/02/2025,4.32,4.29,4.25,4.18,4.22,4.28,4.39,4.49,4.57,4.85,4.79\n"
    )
    parsed = parse_ust_yield_csv(sample_csv)
    assert len(parsed) == 2 and {"y_10y", "y_2y", "y_3m", "y_30y", "date"}.issubset(parsed.columns)
    fin = _finalize_ust_yields([parsed])
    assert fin["slope_10y_2y"].iloc[1] == pytest.approx(0.35)
    assert fin["d_10y"].iloc[1] == pytest.approx(0.03)
    assert fin["era"].iloc[0] == "tightening_2022_plus"

    mock_resp = MagicMock()
    mock_resp.text = sample_csv
    with patch("constance.data._http_get", return_value=mock_resp):
        df = fetch_ust_yield_curve(tmp_path / "ust.csv", start_year=2025, end_year=2025)
    assert len(df) == 2 and (tmp_path / "ust.csv").exists()
    assert len(load_ust_yield_curve(tmp_path / "ust.csv")) == 2
    assert len(load_ust_yield_curve("data/ust_yield_curve.csv")) > 5000
    assert verify_manifest("data", "data/manifest.json") == []


def test_data_loaders_missing_raise_and_existing_load(tmp_path: Path) -> None:
    missing = tmp_path / "nope.csv"
    for fn in (
        load_world_panel,
        load_india_states,
        load_india_monthly,
        load_india_rebase_gva,
        load_us_counties,
        load_us_county_income,
        load_eu_nuts3,
        load_eu_hicp,
        load_owid_co2,
        load_bis_policy_rates,
        load_bis_credit_gap,
        load_bis_long_cpi,
        load_bis_eer_panel,
        load_bis_dsr,
        load_rtdsm_vintages,
        load_ust_yield_curve,
    ):
        with pytest.raises(FileNotFoundError):
            fn(missing)

    assert len(load_world_panel("data/world_panel.csv")) > 10000
    assert len(load_bis_policy_rates("data/bis_policy_rates.csv")) > 900
    assert len(load_rtdsm_vintages("data/rtdsm_vintages.csv")) > 200
    assert len(load_eu_hicp("data/eu_hicp.csv")) > 900
    assert len(load_india_monthly("data/india_monthly.csv")) > 100


def test_panel_proxy_svar_and_gmm_collapsed() -> None:
    rng = np.random.default_rng(21)
    rows = []
    for ent in range(12):
        r, pi, y = 0.0, 0.0, 0.0
        for t in range(45):
            z = rng.normal()
            er = 0.75 * z + rng.normal(scale=0.35)
            ep = -0.35 * er + rng.normal(scale=0.3)
            ey = -0.5 * er + rng.normal(scale=0.3)
            r_n = 0.4 * r + er
            pi_n = 0.5 * pi + ep
            y_n = 0.45 * y + ey
            rows.append({"iso": f"C{ent}", "year": 1970 + t, "r": r_n, "pi": pi_n, "y": y_n, "z": z})
            r, pi, y = r_n, pi_n, y_n
    df = pd.DataFrame(rows)
    res = svar_proxy_panel(df, ["r", "pi", "y"], "z", "iso", "year", shock_idx=0, p=1, horizon=6)
    assert res["n_entities"] == 12
    assert res["first_stage_f"] > 20.0
    assert not res["weak_iv_warning"]
    assert -0.8 < res["impact_vector"][1] < -0.05
    assert "pi" in res["ar_ci_95"] and res["ar_ci_95"]["pi"][0] < res["ar_ci_95"]["pi"][1]

    # Collapsed 1-lag vs full 1-lag vs 2-lag collapsed GMM
    df["lr"] = df.groupby("iso")["r"].shift(1)
    df["l2r"] = df.groupby("iso")["r"].shift(2)
    gm_full = system_gmm_ab(df, "r", ["lr", "pi"], "iso", "year", max_lag_iv=3, collapse=False)
    gm_col = system_gmm_ab(df, "r", ["lr", "pi"], "iso", "year", max_lag_iv=3, collapse=True)
    gm_ar2 = system_gmm_ab(df, "r", ["lr", "l2r", "pi"], "iso", "year", max_lag_iv=3, collapse=True)
    assert gm_col["collapsed"] is True and gm_col["n_instruments"] < gm_full["n_instruments"]
    assert len(gm_ar2["coef"]) == 3


def test_lucasbench_v2_leaderboard_and_example_anchor() -> None:
    sc = score_submission("submissions/example_anchor.py", seed=42, n_per_env=30)
    assert sc["n_worlds"] == 42 and np.isfinite(sc["mean_ood_rmse"])

    lb2 = run_lucasbench_v2_leaderboard(seed=42, n_per_env=25)
    assert lb2["n_worlds"] == 42
    assert len(lb2["summary"]) == 9
    assert len(lb2["world_matrix"]) == 42
    assert "zlb_kink" in lb2["by_family"] and "baseline_v1" in lb2["by_family"]


def test_atlas_svgs_and_full_render_xml_valid(tmp_path: Path) -> None:
    # Empty guards return ""
    assert _svg_dfm_nowcast([], []) == ""
    assert _svg_sdid_fit([], [], [], 2000) == ""
    assert _svg_aci_tasks([]) == ""
    assert _svg_lb2_heatmap({}) == ""
    assert _svg_svar_irf([], [], [], "x") == ""
    assert _svg_tvp_path([], [], [], "x") == ""

    # Full HTML render from real docs/results.json checks API links & all 17 tabs
    res = json.loads(Path("docs/results.json").read_text(encoding="utf-8"))
    manifest = json.loads(Path("data/manifest.json").read_text(encoding="utf-8"))
    diag = res["diagnostics"]
    cases = res["cases"]
    lb = res["leaderboard"]
    adv = res["advanced"]

    # Every SVG helper emits well-formed XML on real production payloads
    svgs = [
        _svg_forest([{"env": "e1", "coef_x": 0.5, "se_x": 0.1}, {"env": "e2", "coef_x": 0.8, "se_x": 0.15}], "x", 0.65),
        _svg_anchor_curve([{"gamma": 0.0, "coef": {"x": 0.3}}, {"gamma": 1.0, "coef": {"x": 0.5}}, {"gamma": 5.0, "coef": {"x": 0.7}}], "x"),
        _svg_rolling([{"mid": 2000, "coef": 0.4, "se": 0.1}, {"mid": 2010, "coef": 0.6, "se": 0.12}]),
        _svg_phase(next(a["phase"] for a in res["audits"] if a.get("phase"))),
        _svg_irf(diag["local_projections"][0]),
        _svg_quantile(diag["quantile_profiles"][0]),
        _svg_spec_curve(diag["spec_curves"][0]),
        _svg_event_study(cases["it_did_event_study"]),
        _svg_synth_control(cases["synth_india_fit"]),
        _svg_honest_did(cases["it_did_honest_did"]["avg_post"]),
        _svg_dm_heatmap(lb["dm_matrix"]),
        _svg_calibration(lb["calibration_curves"]),
        _svg_revisions(diag["revisions"]["series"]),
        _svg_svar_irf([0.0, 0.2, 0.1], [-0.1, 0.0, -0.1], [0.1, 0.4, 0.3], "test"),
        _svg_tvp_path([2000, 2005, 2010, 2015, 2020], [0.2, 0.4, 0.5, 0.6, 0.7], [0.1] * 5, "beta"),
        _svg_dfm_nowcast(adv["dfm_us_gdp_nowcast"]["test_actual"], adv["dfm_us_gdp_nowcast"]["test_pred"]),
        _svg_sdid_fit(
            adv["synthetic_did_it"]["series_years"],
            adv["synthetic_did_it"]["series_treated"],
            adv["synthetic_did_it"]["series_synth"],
            adv["synthetic_did_it"]["treat_time"],
        ),
        _svg_aci_tasks(lb["aci_tasks"]),
        _svg_lb2_heatmap(adv["lucasbench_v2"]),
    ]
    for s in svgs:
        assert s.startswith("<svg")
        ET.fromstring(s)

    html_out = render_atlas_html(
        res["audits"],
        bench=res.get("bench"),
        leaderboard=lb,
        discoveries=res.get("discoveries"),
        diagnostics=diag,
        cases=cases,
        advanced=adv,
        manifest=manifest,
    )
    assert "api/v1/laws/india_taylor_rule.json" in html_out
    assert "apiLiveStatus" in html_out
    assert "LucasBench v2" in html_out
    assert "Panel Proxy-SVAR" in html_out
    assert constance.__version__ == "2.1.0"

    # Static API includes lucasbench_v2 and score field
    api_dir = tmp_path / "api"
    idx = write_static_api(res, api_dir, manifest_path="data/manifest.json")
    assert "lucasbench_v2" in idx["endpoints"]
    laws_list = json.loads((api_dir / "laws.json").read_text(encoding="utf-8"))["laws"]
    assert all("score" in row for row in laws_list)
    assert (api_dir / "lucasbench_v2.json").is_file()
