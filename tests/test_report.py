from pathlib import Path

from constance.report import generate_research_brief


def test_generate_research_brief(tmp_path: Path):
    out = tmp_path / "brief.md"
    dest = generate_research_brief(Path("docs/results.json"), out)
    text = dest.read_text(encoding="utf-8")
    assert "40 macroeconomic relationships" in text
    assert "india_taylor_rule" in text
    assert "Real-Data Zero-Shot OOD Leaderboard" in text
    assert "Synthetic LucasBench" in text
