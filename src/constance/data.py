from __future__ import annotations

import io
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

WB_INDICATORS: dict[str, str] = {
    "inflation": "FP.CPI.TOTL.ZG",
    "gdp_growth": "NY.GDP.MKTP.KD.ZG",
    "unemployment": "SL.UEM.TOTL.ZS",
    "money_growth": "FM.LBL.BMNY.ZG",
    "govt_cons_gdp": "NE.CON.GOVT.ZS",
    "real_rate": "FR.INR.RINR",
    "lending_rate": "FR.INR.LEND",
    "gdp_pc_const": "NY.GDP.PCAP.KD",
    "investment_gdp": "NE.GDI.TOTL.ZS",
    "trade_gdp": "NE.TRD.GNFS.ZS",
}

STATE_CAPITALS: dict[str, tuple[float, float]] = {
    "Andaman & Nicobar Islands": (11.6234, 92.7265),
    "Andhra Pradesh": (16.5062, 80.6480),
    "Arunachal Pradesh": (27.0844, 93.6053),
    "Assam": (26.1445, 91.7362),
    "Bihar": (25.5941, 85.1376),
    "Chhattisgarh": (21.2514, 81.6296),
    "Delhi": (28.6139, 77.2090),
    "Goa": (15.4909, 73.8278),
    "Gujarat": (23.2156, 72.6369),
    "Haryana": (30.7333, 76.7794),
    "Himachal Pradesh": (31.1048, 77.1734),
    "Jharkhand": (23.3441, 85.3096),
    "Karnataka": (12.9716, 77.5946),
    "Kerala": (8.5241, 76.9366),
    "Madhya Pradesh": (23.2599, 77.4126),
    "Maharashtra": (19.0760, 72.8777),
    "Manipur": (24.8170, 93.9368),
    "Meghalaya": (25.5788, 91.8933),
    "Mizoram": (23.7271, 92.7176),
    "Nagaland": (25.6751, 94.1086),
    "Odisha": (20.2961, 85.8245),
    "Punjab": (30.7333, 76.7794),
    "Rajasthan": (26.9124, 75.7873),
    "Sikkim": (27.3314, 88.6138),
    "Tamil Nadu": (13.0827, 80.2707),
    "Telangana": (17.3850, 78.4867),
    "Tripura": (23.8315, 91.2868),
    "Uttar Pradesh": (26.8467, 80.9462),
    "Uttarakhand": (30.3165, 78.0322),
    "West Bengal": (22.5726, 88.3639),
    "Jammu & Kashmir": (34.0837, 74.7973),
    "Puducherry": (11.9416, 79.8083),
    "Chandigarh": (30.7333, 76.7794),
}

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def _http_get(url: str, params: dict[str, Any] | None = None, timeout: int = 30, retries: int = 3) -> requests.Response:
    last_err: Exception | None = None
    headers = {"User-Agent": "constance/0.1 (public macro research)"}
    for attempt in range(retries + 1):
        try:
            resp = requests.get(url, params=params, headers=headers, timeout=timeout)
            if resp.status_code == 429 and attempt < retries:
                retry_after = resp.headers.get("Retry-After")
                wait = int(retry_after) if retry_after and retry_after.isdigit() else 10 * (attempt + 1)
                time.sleep(min(wait, 60))
                continue
            resp.raise_for_status()
            return resp
        except Exception as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(1.5 * (attempt + 1))
    assert last_err is not None
    raise last_err


def _read_wb_indicator_zip(indicator_code: str, col_name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    url = f"https://api.worldbank.org/v2/en/indicator/{indicator_code}"
    resp = _http_get(url, params={"downloadformat": "csv"}, timeout=45)
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        data_files = [n for n in zf.namelist() if n.startswith("API_") and n.endswith(".csv")]
        meta_files = [n for n in zf.namelist() if n.startswith("Metadata_Country_") and n.endswith(".csv")]
        if not data_files:
            raise RuntimeError(f"No API CSV found inside World Bank ZIP for {indicator_code}")
        raw = pd.read_csv(zf.open(data_files[0]), skiprows=4)
        meta = pd.read_csv(zf.open(meta_files[0])) if meta_files else pd.DataFrame()

    year_cols = [c for c in raw.columns if c.isdigit()]
    melted = raw.melt(
        id_vars=["Country Name", "Country Code"],
        value_vars=year_cols,
        var_name="year",
        value_name=col_name,
    )
    melted["year"] = melted["year"].astype(int)
    melted[col_name] = pd.to_numeric(melted[col_name], errors="coerce")
    melted = melted.rename(columns={"Country Name": "country", "Country Code": "iso3"})
    return melted, meta


def fetch_world_panel(
    out_path: Path | str | None = None,
    start_year: int = 1970,
    end_year: int = 2025,
    indicators: dict[str, str] | None = None,
) -> pd.DataFrame:
    ind_map = indicators or WB_INDICATORS
    merged: pd.DataFrame | None = None
    meta_df: pd.DataFrame | None = None

    for col_name, wb_code in ind_map.items():
        part, meta = _read_wb_indicator_zip(wb_code, col_name)
        part = part[(part["year"] >= start_year) & (part["year"] <= end_year)]
        if meta_df is None and not meta.empty:
            meta_df = meta
        if merged is None:
            merged = part
        else:
            merged = merged.merge(part[["iso3", "year", col_name]], on=["iso3", "year"], how="outer")

    assert merged is not None
    if meta_df is not None and "Country Code" in meta_df.columns and "Region" in meta_df.columns:
        keep_meta = meta_df[["Country Code", "Region", "IncomeGroup"]].rename(
            columns={"Country Code": "iso3", "Region": "region", "IncomeGroup": "income_group"}
        )
        merged = merged.merge(keep_meta, on="iso3", how="left")
        # Drop World Bank aggregate rows (empty Region)
        merged = merged[merged["region"].notna() & (merged["region"].astype(str).str.strip() != "")].copy()
    else:
        merged["region"] = "Unknown"
        merged["income_group"] = "Unknown"

    merged = merged.sort_values(["iso3", "year"]).reset_index(drop=True)
    merged["d_unemployment"] = merged.groupby("iso3")["unemployment"].diff()
    merged["d_inflation"] = merged.groupby("iso3")["inflation"].diff()
    merged["lag_inflation"] = merged.groupby("iso3")["inflation"].shift(1)
    merged["d_govt_cons_gdp"] = merged.groupby("iso3")["govt_cons_gdp"].diff()
    merged["log_gdp_pc"] = np.where(merged["gdp_pc_const"] > 0, np.log(merged["gdp_pc_const"]), np.nan)
    merged["gdp_pc_growth"] = merged.groupby("iso3")["log_gdp_pc"].diff() * 100.0
    merged["excess_money_growth"] = merged["money_growth"] - merged["gdp_growth"]
    merged["decade"] = (merged["year"] // 10 * 10).astype(str) + "s"
    merged["period"] = np.where(
        merged["year"] < 1990,
        "1970-1989",
        np.where(
            merged["year"] < 2008,
            "1990-2007",
            np.where(merged["year"] < 2020, "2008-2019", "2020-2025"),
        ),
    )

    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        merged.to_csv(dest, index=False)
    return merged


def _fetch_state_climate(states: list[str], start_year: int, end_year: int) -> pd.DataFrame:
    # NASA POWER monthly endpoint is keyless and avoids per-minute burst limits on long daily queries.
    matched = [s for s in states if s in STATE_CAPITALS]
    if not matched:
        return pd.DataFrame(columns=["state", "year", "monsoon_rain_mm", "annual_temp_c"])

    monsoon_days = {6: 30, 7: 31, 8: 31, 9: 30}
    coord_cache: dict[tuple[float, float], list[dict[str, Any]]] = {}
    rows: list[dict[str, Any]] = []

    for st in matched:
        coords = STATE_CAPITALS[st]
        if coords not in coord_cache:
            lat, lon = coords
            resp = _http_get(
                "https://power.larc.nasa.gov/api/temporal/monthly/point",
                params={
                    "parameters": "PRECTOTCORR,T2M",
                    "community": "AG",
                    "longitude": lon,
                    "latitude": lat,
                    "start": start_year,
                    "end": end_year,
                    "format": "JSON",
                },
                timeout=40,
            )
            params_data = resp.json().get("properties", {}).get("parameter", {})
            precip = params_data.get("PRECTOTCORR", {})
            temp = params_data.get("T2M", {})

            yearly: list[dict[str, Any]] = []
            for yr in range(start_year, end_year + 1):
                m_vals = []
                for m, days in monsoon_days.items():
                    v = precip.get(f"{yr}{m:02d}")
                    if v is not None and float(v) > -900:
                        m_vals.append(float(v) * days)
                t_vals = []
                for m in range(1, 13):
                    v = temp.get(f"{yr}{m:02d}")
                    if v is not None and float(v) > -900:
                        t_vals.append(float(v))
                yearly.append({
                    "year": yr,
                    "monsoon_rain_mm": float(np.sum(m_vals)) if len(m_vals) == 4 else np.nan,
                    "annual_temp_c": float(np.mean(t_vals)) if len(t_vals) >= 10 else np.nan,
                })
            coord_cache[coords] = yearly

        for rec in coord_cache[coords]:
            rows.append({"state": st, **rec})
    return pd.DataFrame(rows)


def fetch_india_states(
    out_path: Path | str | None = None,
    start_fy: int = 2011,
    end_fy: int = 2024,
) -> pd.DataFrame:
    nas_rows: list[dict[str, Any]] = []
    for fy in range(start_fy, end_fy + 1):
        fy_label = f"{fy}-{str(fy + 1)[-2:]}"
        page = 1
        while True:
            resp = _http_get(
                "https://api.mospi.gov.in/api/nas/getNASData",
                params={"indicator_code": 23, "frequency_code": 1, "year": fy_label, "limit": 50, "page": page},
                timeout=30,
            )
            payload = resp.json()
            data = payload.get("data", [])
            for rec in data:
                nas_rows.append({
                    "state": str(rec.get("state", "")).strip(),
                    "fy": str(rec.get("year", fy_label)).strip(),
                    "year": int(fy),
                    "base_year": str(rec.get("base_year", "")).strip(),
                    "gsdp_current_cr": pd.to_numeric(rec.get("current_price"), errors="coerce"),
                    "gsdp_const_cr": pd.to_numeric(rec.get("constant_price"), errors="coerce"),
                })
            meta = payload.get("meta_data", {})
            if page >= int(meta.get("totalPages", 1)) or not data:
                break
            page += 1

    df = pd.DataFrame(nas_rows).drop_duplicates(subset=["state", "year"]).sort_values(["state", "year"]).reset_index(drop=True)
    df["gsdp_growth"] = df.groupby("state")["gsdp_const_cr"].pct_change() * 100.0
    df["gsdp_deflator"] = np.where(df["gsdp_const_cr"] > 0, df["gsdp_current_cr"] / df["gsdp_const_cr"] * 100.0, np.nan)
    df["deflator_inflation"] = df.groupby("state")["gsdp_deflator"].pct_change() * 100.0
    df["lag_gsdp_growth"] = df.groupby("state")["gsdp_growth"].shift(1)
    df["lag_deflator_inflation"] = df.groupby("state")["deflator_inflation"].shift(1)

    climate = _fetch_state_climate(sorted(df["state"].unique().tolist()), start_fy, end_fy)
    if not climate.empty:
        clim_mean = climate.groupby("state")[["monsoon_rain_mm", "annual_temp_c"]].transform("mean")
        climate["monsoon_rain_anom_pct"] = (climate["monsoon_rain_mm"] - clim_mean["monsoon_rain_mm"]) / clim_mean["monsoon_rain_mm"] * 100.0
        climate["temp_anom_c"] = climate["annual_temp_c"] - clim_mean["annual_temp_c"]
        df = df.merge(climate, on=["state", "year"], how="left")

    df["regime"] = np.where(
        df["year"] < 2016,
        "pre_it_2011_2015",
        np.where(df["year"] < 2020, "it_2016_2019", "post_2020"),
    )
    # Coarser regional buckets for cross-state invariance tests
    north = {"Delhi", "Haryana", "Himachal Pradesh", "Jammu & Kashmir", "Punjab", "Rajasthan", "Uttar Pradesh", "Uttarakhand", "Chandigarh"}
    south = {"Andhra Pradesh", "Karnataka", "Kerala", "Puducherry", "Tamil Nadu", "Telangana"}
    west = {"Goa", "Gujarat", "Madhya Pradesh", "Maharashtra", "Chhattisgarh"}
    def _zone(st: str) -> str:
        if st in north:
            return "North"
        if st in south:
            return "South"
        if st in west:
            return "West_Central"
        return "East_NE"
    df["zone"] = df["state"].map(_zone)

    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(dest, index=False)
    return df


def load_world_panel(path: Path | str | None = None) -> pd.DataFrame:
    src = Path(path) if path else DATA_DIR / "world_panel.csv"
    if not src.exists():
        raise FileNotFoundError(f"World panel snapshot not found at {src}. Run `constance fetch`.")
    return pd.read_csv(src)


def load_india_states(path: Path | str | None = None) -> pd.DataFrame:
    src = Path(path) if path else DATA_DIR / "india_states.csv"
    if not src.exists():
        raise FileNotFoundError(f"India states snapshot not found at {src}. Run `constance fetch`.")
    return pd.read_csv(src)
