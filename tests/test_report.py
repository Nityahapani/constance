from pathlib import Path

from constance.report import generate_research_brief


def test_generate_research_brief(tmp_path: Path):
    out = tmp_path / "brief.md"
    dest = generate_research_brief(Path("docs/results.json"), out)
    text = dest.read_text(encoding="utf-8")
    assert "150 macroeconomic relationships" in text
    assert "Wilcoxon p" in text
    assert "CCEMG" in text
    assert "Assumptions and Limitations" in text
    assert "india_taylor_rule" in text
    assert "HonestDiD" in text
    assert "Pesaran CD" in text
    assert "Real-Time Macro Revision Auditing" in text
    assert "Conformal Coverage Calibration" in text
    assert "Real-Data Zero-Shot OOD Leaderboard" in text
    assert "Synthetic LucasBench" in text
    assert "Flagship Econometrics" in text
