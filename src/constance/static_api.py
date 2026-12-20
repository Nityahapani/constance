"""Static REST-like JSON API generator for GitHub Pages (`docs/api/v1/`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else (o.item() if hasattr(o, "item") else str(o))),
        encoding="utf-8",
    )


def write_static_api(
    results: dict[str, Any],
    out_dir: Path | str,
    manifest_path: Path | str | None = None,
) -> dict[str, Any]:
    """Generate static JSON endpoints under docs/api/v1/."""
    base = Path(out_dir)
    laws_dir = base / "laws"
    laws_dir.mkdir(parents=True, exist_ok=True)

    audits = results.get("audits", [])
    law_index = []
    for a in audits:
        lid = str(a["name"])
        law_index.append({
            "id": lid,
            "dataset": a.get("dataset"),
            "target": a.get("target"),
            "predictors": a.get("predictors"),
            "env_col": a.get("env_col"),
            "verdict": a.get("verdict"),
            "score": a.get("autonomy_score"),
            "autonomy_score": a.get("autonomy_score"),
            "n_obs": a.get("n_obs"),
            "n_envs": a.get("n_envs"),
            "loeo_r2_mean": a.get("loeo_r2_mean"),
            "heterogeneity_p": a.get("heterogeneity_p"),
            "href": f"laws/{lid}.json",
        })
        _dump(laws_dir / f"{lid}.json", a)

    _dump(base / "laws.json", {"count": len(law_index), "laws": law_index})
    _dump(base / "leaderboard.json", results.get("leaderboard") or {})
    _dump(base / "lucasbench.json", results.get("bench") or {})
    _dump(base / "lucasbench_v2.json", (results.get("advanced") or {}).get("lucasbench_v2") or {})
    _dump(base / "diagnostics.json", results.get("diagnostics") or {})
    _dump(base / "cases.json", results.get("cases") or {})
    _dump(base / "advanced.json", results.get("advanced") or {})

    manifest_obj: dict[str, Any] = {}
    if manifest_path and Path(manifest_path).exists():
        manifest_obj = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    _dump(base / "manifest.json", manifest_obj)

    index = {
        "api_version": "v1",
        "law_count": len(law_index),
        "dataset_count": manifest_obj.get("dataset_count", 0),
        "total_rows": manifest_obj.get("total_rows", 0),
        "endpoints": {
            "laws": "laws.json",
            "law_detail": "laws/{id}.json",
            "leaderboard": "leaderboard.json",
            "lucasbench": "lucasbench.json",
            "lucasbench_v2": "lucasbench_v2.json",
            "diagnostics": "diagnostics.json",
            "cases": "cases.json",
            "advanced": "advanced.json",
            "manifest": "manifest.json",
        },
    }
    _dump(base / "index.json", index)
    return index
