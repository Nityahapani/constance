import json
from pathlib import Path

from constance.cli import main


def test_cli_phase_and_simulate(capsys):
    assert main([
        "phase",
        "--csv", "data/world_panel.csv",
        "--target", "d_unemployment",
        "--predictor", "gdp_growth",
        "--regime-col", "log_gdp_pc",
        "--bins", "4",
    ]) == 0
    ph = json.loads(capsys.readouterr().out)
    assert len(ph["cells"]) == 4

    assert main([
        "simulate",
        "--csv", "data/india_rebase_gva.csv",
        "--target", "gva_growth",
        "--predictors", "lag_gva_growth",
        "--env-col", "base_regime",
        "--shock", "lag_gva_growth=2.0",
    ]) == 0
    sim = json.loads(capsys.readouterr().out)
    assert "pooled_ols" in sim and "anchor" in sim


def test_cli_validate_and_leaderboard(tmp_path: Path):
    assert main(["validate-laws", "--laws-dir", "laws", "--data-dir", "data"]) == 0
    lb_out = tmp_path / "lb.json"
    assert main(["leaderboard", "--data-dir", "data", "--out", str(lb_out)]) == 0
    lb = json.loads(lb_out.read_text(encoding="utf-8"))
    assert len(lb["tasks"]) >= 5


def test_cli_bench_and_atlas(tmp_path: Path):
    bench_out = tmp_path / "bench.json"
    assert main(["bench", "--n-per-env", "80", "--out", str(bench_out)]) == 0
    payload = json.loads(bench_out.read_text(encoding="utf-8"))
    assert len(payload["worlds"]) == 12

    atlas_out = tmp_path / "index.html"
    json_out = tmp_path / "results.json"
    assert main(["atlas", "--laws-dir", "laws", "--data-dir", "data", "--out", str(atlas_out), "--json-out", str(json_out)]) == 0
    html_text = atlas_out.read_text(encoding="utf-8")
    assert "okun_law" in html_text
    assert "india_taylor_rule" in html_text
    assert "environmental_kuznets" in html_text
    assert "erpt_global" in html_text
    assert "tab-leaderboard" in html_text
    assert "tab-spatial" in html_text
    assert "tab-revisions" in html_text
    assert "tab-forecast" in html_text
    assert "location.hash.match" in html_text
    assert len(json.loads(json_out.read_text(encoding="utf-8"))["audits"]) == 150
    if Path("docs/index.html").exists():
        full_html = Path("docs/index.html").read_text(encoding="utf-8")
        assert "CCEMG" in full_html
        assert "Wilcoxon p" in full_html
        assert "Two-state Gaussian Markov regime switching" in full_html
        assert "tab-svar" in full_html
        assert "tab-tvp" in full_html
        assert "tab-pcausal" in full_html
        assert "tab-api" in full_html


def test_cli_new_diagnostics_commands(capsys):
    assert main([
        "spatial", "--csv", "data/eu_hicp.csv", "--target", "hicp_all",
        "--predictors", "hicp_energy,hicp_core", "--entity-col", "geo", "--time-col", "year",
    ]) == 0
    sp = json.loads(capsys.readouterr().out)
    assert "pesaran_cd" in sp and "cce_dk" in sp

    assert main([
        "coint", "--csv", "data/india_monthly.csv", "--y", "cpi_general_infl", "--x", "cpi_food_infl",
    ]) == 0
    assert "cointegrated_5pct" in json.loads(capsys.readouterr().out)

    assert main([
        "granger", "--csv", "data/india_monthly.csv", "--vars", "repo_rate,cpi_general_infl", "--time-col", "time_index", "--max-lag", "2",
    ]) == 0
    assert "edges" in json.loads(capsys.readouterr().out)

    assert main([
        "revisions", "--csv", "data/rtdsm_vintages.csv", "--first", "gdp_qoq_first", "--final", "gdp_qoq_final",
        "--target-first", "cons_qoq_first", "--preds-first", "gdp_qoq_first",
        "--target-final", "cons_qoq_final", "--preds-final", "gdp_qoq_final",
    ]) == 0
    rv = json.loads(capsys.readouterr().out)
    assert "summary" in rv and "audit" in rv

    assert main([
        "compare-forecasts", "--csv", "data/rtdsm_vintages.csv", "--target", "gdp_qoq_final",
        "--pred-a", "gdp_qoq_first", "--pred-b", "lag_gdp_qoq_final",
    ]) == 0
    assert "dm_stat" in json.loads(capsys.readouterr().out)
