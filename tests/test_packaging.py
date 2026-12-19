from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import constance


def test_version_and_py_typed() -> None:
    assert constance.__version__ == "2.0.0"
    pkg_dir = Path(constance.__file__).resolve().parent
    assert (pkg_dir / "py.typed").is_file()


def test_module_entrypoint_version_and_help() -> None:
    ver = subprocess.run(
        [sys.executable, "-m", "constance", "--version"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert f"constance {constance.__version__}" in ver.stdout.strip()

    hlp = subprocess.run(
        [sys.executable, "-m", "constance", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    for cmd in ("audit", "discover", "validate-laws", "atlas", "report", "case-studies", "bench", "leaderboard", "drift", "filter", "formula"):
        assert cmd in hlp.stdout
