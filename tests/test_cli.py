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
    assert len(payload["worlds"]) == 10

    atlas_out = tmp_path / "index.html"
    json_out = tmp_path / "results.json"
    assert main(["atlas", "--laws-dir", "laws", "--data-dir", "data", "--out", str(atlas_out), "--json-out", str(json_out)]) == 0
    html_text = atlas_out.read_text(encoding="utf-8")
    assert "okun_law" in html_text
    assert "india_taylor_rule" in html_text
    assert "environmental_kuznets" in html_text
    assert "erpt_global" in html_text
    assert "tab-leaderboard" in html_text
    assert len(json.loads(json_out.read_text(encoding="utf-8"))["audits"]) == 35
