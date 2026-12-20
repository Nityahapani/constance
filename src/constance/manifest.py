"""Dataset manifest (SHA-256, schema, provenance) and optional Parquet export."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

SOURCES: dict[str, str] = {
    "world_panel.csv": "World Bank Open Data bulk CSV ZIP (25 indicators, 217 economies)",
    "us_counties.csv": "US BEA CAGDP1.zip real county GDP",
    "us_county_income.csv": "US BEA CAINC1.zip personal income and population (1970-2025)",
    "eu_nuts3.csv": "Eurostat nama_10r_3gdp NUTS-3 regional GDP",
    "owid_co2_panel.csv": "Our World in Data owid-co2-data.csv (223 countries, 1960-2025)",
    "bis_long_cpi.csv": "BIS SDMX v2 WS_LONG_CPI monthly CPI (15 economies, 1970-2025)",
    "bis_eer_panel.csv": "BIS SDMX v2 WS_EER nominal broad EER + WS_LONG_CPI",
    "bis_credit_gap.csv": "BIS SDMX v2 WS_CREDIT_GAP + World Bank macro",
    "bis_dsr.csv": "BIS SDMX v2 WS_DSR debt-service ratios + World Bank macro",
    "bis_policy_rates.csv": "BIS SDMX v2 WS_CBPOL policy rates + World Bank macro",
    "bis_property_prices.csv": "BIS SDMX v2 WS_SPP real residential property prices (61 economies)",
    "bis_total_credit.csv": "BIS SDMX v2 WS_TC 2.0 total private non-financial credit (% GDP)",
    "eu_hicp.csv": "Eurostat prc_hicp_aind annual HICP decomposition",
    "india_states.csv": "MoSPI eSankhyiki NAS state GSDP + NASA POWER weather anomalies",
    "india_rebase_gva.csv": "MoSPI eSankhyiki NAS 2011-12 vs 2022-23 sectoral GVA",
    "india_monthly.csv": "MoSPI eSankhyiki CPI/IIP + BIS M.IN repo rate (2013-2025)",
    "rtdsm_vintages.csv": "Philadelphia Fed RTDSM (ROUTPUT/P/RCON, 1966-2026)",
    "jst_macrohistory.csv": "Jorda-Schularick-Taylor Macrohistory DB R6 (1870-2020, 18 AEs)",
    "wb_commodities_monthly.csv": "World Bank Pink Sheet monthly commodity price indices (1960-2024)",
    "ust_yield_curve.csv": "US Treasury daily par yield curve rates (1M-30Y, 2006-2026)",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_manifest(data_dir: Path | str, out_path: Path | str | None = None) -> dict[str, Any]:
    dd = Path(data_dir)
    entries: list[dict[str, Any]] = []
    total_rows = 0
    total_bytes = 0
    for p in sorted(dd.glob("*.csv")):
        df = pd.read_csv(p, low_memory=False)
        n_bytes = p.stat().st_size
        total_rows += len(df)
        total_bytes += n_bytes
        entries.append({
            "file": p.name,
            "rows": int(len(df)),
            "cols": int(len(df.columns)),
            "bytes": int(n_bytes),
            "sha256": sha256_file(p),
            "source": SOURCES.get(p.name, "public keyless dataset"),
            "columns": list(df.columns),
            "dtypes": {c: str(dt) for c, dt in df.dtypes.items()},
        })
    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset_count": len(entries),
        "total_rows": total_rows,
        "total_bytes": total_bytes,
        "datasets": entries,
    }
    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def verify_manifest(data_dir: Path | str, manifest_path: Path | str) -> list[str]:
    dd = Path(data_dir)
    data = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    errors: list[str] = []
    for entry in data.get("datasets", []):
        p = dd / entry["file"]
        if not p.exists():
            errors.append(f"missing file: {entry['file']}")
            continue
        actual = sha256_file(p)
        if actual != entry["sha256"]:
            errors.append(f"sha256 mismatch: {entry['file']}")
    return errors


def export_parquet_snapshots(data_dir: Path | str, out_dir: Path | str) -> dict[str, Any]:
    """Export all CSVs to zstd-compressed Parquet (requires optional constance[parquet])."""
    try:
        import pyarrow  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("Install optional extra `constance[parquet]` (pyarrow) for Parquet export.") from exc
    dd = Path(data_dir)
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    exported: list[dict[str, Any]] = []
    for p in sorted(dd.glob("*.csv")):
        df = pd.read_csv(p, low_memory=False)
        dest = od / (p.stem + ".parquet")
        df.to_parquet(dest, index=False, compression="zstd")
        exported.append({"file": dest.name, "csv_bytes": p.stat().st_size, "parquet_bytes": dest.stat().st_size})
    return {"count": len(exported), "files": exported}
