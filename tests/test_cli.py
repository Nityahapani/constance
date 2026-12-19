import json
from pathlib import Path

from constance.cli import main


def test_cli_bench_and_atlas(tmp_path: Path):
    bench_out = tmp_path / "bench.json"
    assert main(["bench", "--n-per-env", "80", "--out", str(bench_out)]) == 0
    payload = json.loads(bench_out.read_text(encoding="utf-8"))
    assert len(payload["worlds"]) == 6

    atlas_out = tmp_path / "index.html"
    json_out = tmp_path / "results.json"
    assert main(["atlas", "--laws-dir", "laws", "--data-dir", "data", "--out", str(atlas_out), "--json-out", str(json_out)]) == 0
    html_text = atlas_out.read_text(encoding="utf-8")
    assert "okun_law" in html_text
    assert "india_monsoon_gsdp" in html_text
    assert len(json.loads(json_out.read_text(encoding="utf-8"))["audits"]) == 6
