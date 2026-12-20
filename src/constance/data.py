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
    "fixed_cap_gdp": "NE.GDI.FTOT.ZS",
    "gross_savings_gdp": "NY.GDS.TOTL.ZS",
    "current_account_gdp": "BN.CAB.XOKA.GD.ZS",
    "govt_debt_gdp": "GC.DOD.TOTL.GD.ZS",
    "pop_growth": "SP.POP.GROW",
    "price_level_ratio": "PA.NUS.PPPC.RF",
    "fdi_gdp": "BX.KLT.DINV.WD.GD.ZS",
    "trade_gdp": "NE.TRD.GNFS.ZS",
    "private_credit_gdp": "FS.AST.PRVT.GD.ZS",
    "gini": "SI.POV.GINI",
    "female_lfpr": "SL.TLF.CACT.FE.ZS",
    "life_expectancy": "SP.DYN.LE00.IN",
    "infant_mortality": "SP.DYN.IMRT.IN",
    "agri_share_gdp": "NV.AGR.TOTL.ZS",
    "secondary_enroll": "SE.SEC.ENRR",
    "fx_reserves_months": "FI.RES.TOTL.MO",
}

BIS_TO_ISO3: dict[str, str] = {
    "AR": "ARG", "AU": "AUS", "BR": "BRA", "CA": "CAN", "CH": "CHE", "CL": "CHL",
    "CN": "CHN", "CO": "COL", "CZ": "CZE", "DK": "DNK", "GB": "GBR", "HK": "HKG",
    "HU": "HUN", "ID": "IDN", "IL": "ISR", "IN": "IND", "IS": "ISL", "JP": "JPN",
    "KR": "KOR", "KW": "KWT", "MA": "MAR", "MK": "MKD", "MX": "MEX", "MY": "MYS",
    "NO": "NOR", "NZ": "NZL", "PE": "PER", "PH": "PHL", "PL": "POL", "RO": "ROU",
    "RS": "SRB", "RU": "RUS", "SA": "SAU", "SE": "SWE", "TH": "THA", "TR": "TUR",
    "US": "USA", "ZA": "ZAF",
}

BIS_AE_CODES: set[str] = {"AU", "CA", "CH", "DK", "GB", "HK", "IL", "IS", "JP", "KR", "NO", "NZ", "SE", "US", "XM"}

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
    merged["log_gdp_pc"] = np.log(np.where(merged["gdp_pc_const"] > 0, merged["gdp_pc_const"], np.nan))
    merged["gdp_pc_growth"] = merged.groupby("iso3")["log_gdp_pc"].diff() * 100.0
    merged["excess_money_growth"] = merged["money_growth"] - merged["gdp_growth"]
    if "gross_savings_gdp" in merged.columns and "investment_gdp" in merged.columns:
        merged["saving_minus_inv"] = merged["gross_savings_gdp"] - merged["investment_gdp"]
    if "govt_debt_gdp" in merged.columns:
        merged["lag_govt_debt_gdp"] = merged.groupby("iso3")["govt_debt_gdp"].shift(1)
    if "price_level_ratio" in merged.columns:
        merged["log_price_level"] = np.log(np.where(merged["price_level_ratio"] > 0, merged["price_level_ratio"], np.nan))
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
    df["gsdp_growth"] = df.groupby("state")["gsdp_const_cr"].pct_change(fill_method=None) * 100.0
    df["log_gsdp"] = np.where(df["gsdp_const_cr"] > 0, np.log(df["gsdp_const_cr"]), np.nan)
    df["lag_log_gsdp"] = df.groupby("state")["log_gsdp"].shift(1)
    df["gsdp_deflator"] = np.where(df["gsdp_const_cr"] > 0, df["gsdp_current_cr"] / df["gsdp_const_cr"] * 100.0, np.nan)
    df["deflator_inflation"] = df.groupby("state")["gsdp_deflator"].pct_change(fill_method=None) * 100.0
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


BEA_REGIONS: dict[int, str] = {
    1: "New England",
    2: "Mideast",
    3: "Great Lakes",
    4: "Plains",
    5: "Southeast",
    6: "Southwest",
    7: "Rocky Mountain",
    8: "Far West",
}

EU_MACRO_REGIONS: dict[str, str] = {
    "AT": "West", "BE": "West", "DE": "West", "FR": "West", "LI": "West", "LU": "West", "NL": "West", "CH": "West",
    "DK": "North", "EE": "North", "FI": "North", "IE": "North", "IS": "North", "LT": "North", "LV": "North", "NO": "North", "SE": "North", "UK": "North",
    "CY": "South", "EL": "South", "ES": "South", "HR": "South", "IT": "South", "ME": "South", "MK": "South", "MT": "South", "PT": "South", "RS": "South", "SI": "South", "AL": "South",
    "BG": "East", "CZ": "East", "HU": "East", "PL": "East", "RO": "East", "SK": "East",
}

_REVISION_PRIORITY: dict[str, int] = {
    "First Advance Estimates": 1,
    "Second Advance Estimates": 2,
    "Provisional Estimates": 3,
    "First Revised Estimates": 4,
    "Second Revised Estimates": 5,
    "Third Revised Estimates": 6,
    "Final Estimates": 7,
}


def fetch_us_counties(
    out_path: Path | str | None = None,
    start_year: int = 2010,
    end_year: int = 2025,
) -> pd.DataFrame:
    resp = _http_get("https://apps.bea.gov/regional/zip/CAGDP1.zip", timeout=60)
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        matches = [n for n in zf.namelist() if "ALL_AREAS" in n and n.endswith(".csv")]
        if not matches:
            raise RuntimeError("CAGDP1 ALL_AREAS CSV not found in BEA archive")
        raw = pd.read_csv(zf.open(matches[0]), encoding="latin1", dtype={"GeoFIPS": str, "GeoName": str})

    raw["fips"] = raw["GeoFIPS"].str.replace('"', "", regex=False).str.strip()
    raw["region_code"] = pd.to_numeric(raw["Region"], errors="coerce")
    # Exclude national (00000) and state totals (XX000)
    raw = raw[~raw["fips"].str.endswith("000") & raw["LineCode"].isin([1, 3])].copy()
    raw["county"] = raw["GeoName"].astype(str).str.strip()
    raw["state_abbr"] = raw["county"].str.rsplit(",", n=1).str[-1].str.strip().str.replace("*", "", regex=False)
    raw["bea_region"] = raw["region_code"].map(BEA_REGIONS).fillna("Other")

    year_cols = [c for c in raw.columns if c.isdigit() and start_year <= int(c) <= end_year]
    parts = {}
    for line_code, col_name in [(1, "real_gdp_k"), (3, "nom_gdp_k")]:
        sub = raw[raw["LineCode"] == line_code]
        m = sub.melt(
            id_vars=["fips", "county", "state_abbr", "bea_region"],
            value_vars=year_cols,
            var_name="year",
            value_name=col_name,
        )
        m["year"] = m["year"].astype(int)
        m[col_name] = pd.to_numeric(m[col_name], errors="coerce")
        parts[col_name] = m

    df = parts["real_gdp_k"].merge(
        parts["nom_gdp_k"][["fips", "year", "nom_gdp_k"]],
        on=["fips", "year"],
        how="outer",
    )
    df = df.sort_values(["fips", "year"]).reset_index(drop=True)
    df["real_gdp_growth"] = df.groupby("fips")["real_gdp_k"].pct_change(fill_method=None) * 100.0
    df["deflator"] = np.where(df["real_gdp_k"] > 0, df["nom_gdp_k"] / df["real_gdp_k"] * 100.0, np.nan)
    df["deflator_inflation"] = df.groupby("fips")["deflator"].pct_change(fill_method=None) * 100.0
    df["log_real_gdp"] = np.where(df["real_gdp_k"] > 0, np.log(df["real_gdp_k"]), np.nan)
    df["lag_log_real_gdp"] = df.groupby("fips")["log_real_gdp"].shift(1)
    df["lag_gdp_growth"] = df.groupby("fips")["real_gdp_growth"].shift(1)
    df["period"] = np.where(df["year"] < 2020, "2010-2019", "2020-2025")

    df = df.dropna(subset=["real_gdp_k"]).reset_index(drop=True)
    num_cols = ["real_gdp_growth", "deflator", "deflator_inflation", "log_real_gdp", "lag_log_real_gdp", "lag_gdp_growth"]
    df[num_cols] = df[num_cols].round(4)

    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(dest, index=False)
    return df


def _parse_eurostat_jsonstat(payload: dict[str, Any], value_col: str) -> pd.DataFrame:
    dims = payload["id"]
    sizes = payload["size"]
    cat_index = {d: payload["dimension"][d]["category"]["index"] for d in dims}
    inv_index = {d: {idx: code for code, idx in cat_index[d].items()} for d in dims}
    strides = []
    prod = 1
    for s in reversed(sizes):
        strides.append(prod)
        prod *= s
    strides.reverse()

    rows = []
    for flat_key, val in payload.get("value", {}).items():
        k = int(flat_key)
        rec: dict[str, Any] = {value_col: float(val)}
        for d, st, sz in zip(dims, strides, sizes):
            idx = (k // st) % sz
            rec[d] = inv_index[d][idx]
        rows.append(rec)
    return pd.DataFrame(rows)


def fetch_eu_nuts3(
    out_path: Path | str | None = None,
    start_year: int = 2010,
    end_year: int = 2024,
) -> pd.DataFrame:
    url = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/nama_10r_3gdp"
    r_hab = _http_get(url, params={"unit": "EUR_HAB", "sinceTimePeriod": start_year}, timeout=60).json()
    r_mio = _http_get(url, params={"unit": "MIO_EUR", "sinceTimePeriod": start_year}, timeout=60).json()

    df_hab = _parse_eurostat_jsonstat(r_hab, "gdp_pc_eur")
    df_mio = _parse_eurostat_jsonstat(r_mio, "gdp_mio_eur")
    df = df_hab[["geo", "time", "gdp_pc_eur"]].merge(
        df_mio[["geo", "time", "gdp_mio_eur"]],
        on=["geo", "time"],
        how="outer",
    )
    # NUTS-3 regions have exactly 5 characters (e.g., DE300, FR101).
    df = df[df["geo"].astype(str).str.len() == 5].copy()
    df["year"] = pd.to_numeric(df["time"], errors="coerce").astype("Int64")
    df = df[(df["year"] >= start_year) & (df["year"] <= end_year)].copy()
    df["year"] = df["year"].astype(int)
    df = df.drop(columns=["time"])
    df["country"] = df["geo"].str[:2]
    df["eu_region"] = df["country"].map(EU_MACRO_REGIONS).fillna("Other")
    df = df.sort_values(["geo", "year"]).reset_index(drop=True)

    df["log_gdp_pc"] = np.where(df["gdp_pc_eur"] > 0, np.log(df["gdp_pc_eur"]), np.nan)
    df["lag_log_gdp_pc"] = df.groupby("geo")["log_gdp_pc"].shift(1)
    df["gdp_pc_growth"] = df.groupby("geo")["gdp_pc_eur"].pct_change(fill_method=None) * 100.0
    df["gdp_growth"] = df.groupby("geo")["gdp_mio_eur"].pct_change(fill_method=None) * 100.0
    df["lag_gdp_pc_growth"] = df.groupby("geo")["gdp_pc_growth"].shift(1)
    df["period"] = np.where(df["year"] < 2020, "2010-2019", "2020-2024")
    num_cols = ["log_gdp_pc", "lag_log_gdp_pc", "gdp_pc_growth", "gdp_growth", "lag_gdp_pc_growth"]
    df[num_cols] = df[num_cols].round(4)

    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(dest, index=False)
    return df


def _fetch_mospi_gva_base(base_year: str, years: list[str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for fy in years:
        page = 1
        while True:
            resp = _http_get(
                "https://api.mospi.gov.in/api/nas/getNASData",
                params={
                    "indicator_code": 1,
                    "frequency_code": 1,
                    "base_year": base_year,
                    "year": fy,
                    "limit": 50,
                    "page": page,
                },
                timeout=30,
            )
            payload = resp.json()
            data = payload.get("data", [])
            for rec in data:
                if rec.get("subindustry") or rec.get("institutional_sector") or rec.get("quarter"):
                    continue
                industry = str(rec.get("industry", "")).strip()
                if not industry:
                    continue
                rev = str(rec.get("revision", "")).strip()
                rows.append({
                    "base_year": str(rec.get("base_year", base_year)).strip(),
                    "fy": str(rec.get("year", fy)).strip(),
                    "year": int(str(rec.get("year", fy))[:4]),
                    "industry": industry,
                    "revision": rev,
                    "rev_rank": _REVISION_PRIORITY.get(rev, 0),
                    "current_price_cr": pd.to_numeric(rec.get("current_price"), errors="coerce"),
                    "constant_price_cr": pd.to_numeric(rec.get("constant_price"), errors="coerce"),
                })
            meta = payload.get("meta_data", {})
            if page >= int(meta.get("totalPages", 1)) or not data:
                break
            page += 1
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df = df.sort_values(["base_year", "year", "industry", "rev_rank"]).drop_duplicates(
        subset=["base_year", "year", "industry"], keep="last"
    )
    return df.drop(columns=["rev_rank"]).reset_index(drop=True)


def fetch_india_rebase_gva(out_path: Path | str | None = None) -> pd.DataFrame:
    years_2011 = ["2017-18", "2018-19", "2019-20", "2020-21", "2021-22", "2022-23", "2023-24"]
    years_2022 = ["2022-23", "2023-24", "2024-25", "2025-26"]
    df_old = _fetch_mospi_gva_base("2011-12", years_2011)
    df_new = _fetch_mospi_gva_base("2022-23", years_2022)
    df = pd.concat([df_old, df_new], ignore_index=True)
    if df.empty:
        return df

    df = df.sort_values(["base_year", "industry", "year"]).reset_index(drop=True)
    df["gva_growth"] = df.groupby(["base_year", "industry"])["constant_price_cr"].pct_change(fill_method=None) * 100.0
    df["deflator"] = np.where(
        df["constant_price_cr"] > 0, df["current_price_cr"] / df["constant_price_cr"] * 100.0, np.nan
    )
    df["deflator_inflation"] = df.groupby(["base_year", "industry"])["deflator"].pct_change(fill_method=None) * 100.0
    df["lag_gva_growth"] = df.groupby(["base_year", "industry"])["gva_growth"].shift(1)
    df["base_regime"] = np.where(df["base_year"] == "2022-23", "base_2022_23", "base_2011_12")
    num_cols = ["gva_growth", "deflator", "deflator_inflation", "lag_gva_growth"]
    df[num_cols] = df[num_cols].round(4)

    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(dest, index=False)
    return df


def fetch_bis_policy_rates(
    out_path: Path | str | None = None,
    start_year: int = 2000,
    world_panel_path: Path | str | None = None,
) -> pd.DataFrame:
    resp = _http_get(
        "https://stats.bis.org/api/v2/data/dataflow/BIS/WS_CBPOL/1.0/M.",
        params={"startPeriod": f"{start_year}-01", "format": "csv"},
        timeout=60,
    )
    raw = pd.read_csv(io.StringIO(resp.text))
    raw["year"] = raw["TIME_PERIOD"].astype(str).str[:4].astype(int)
    raw["month"] = raw["TIME_PERIOD"].astype(str).str[5:7].astype(int)
    raw["policy_rate"] = pd.to_numeric(raw["OBS_VALUE"], errors="coerce")
    raw = raw.dropna(subset=["policy_rate"]).copy()

    annual = raw.groupby(["REF_AREA", "year"], as_index=False)["policy_rate"].mean()
    annual = annual.rename(columns={"REF_AREA": "bis_area"})
    annual["iso3"] = annual["bis_area"].map(BIS_TO_ISO3)
    annual["econ_group"] = np.where(annual["bis_area"].isin(BIS_AE_CODES), "AE", "EM")
    annual["period"] = np.where(
        annual["year"] < 2009,
        "2000-2008",
        np.where(annual["year"] < 2020, "2009-2019", "2020-2026"),
    )
    annual = annual.sort_values(["bis_area", "year"]).reset_index(drop=True)
    annual["lag_policy_rate"] = annual.groupby("bis_area")["policy_rate"].shift(1)
    annual["d_policy_rate"] = annual.groupby("bis_area")["policy_rate"].diff()

    wp_src = Path(world_panel_path) if world_panel_path else DATA_DIR / "world_panel.csv"
    if wp_src.exists():
        wp = pd.read_csv(wp_src)[["iso3", "year", "inflation", "gdp_growth", "income_group", "region"]]
        annual = annual.merge(wp, on=["iso3", "year"], how="left")
        annual["real_policy_rate"] = annual["policy_rate"] - annual["inflation"]
    annual["policy_rate"] = annual["policy_rate"].round(4)
    for col in ("lag_policy_rate", "d_policy_rate", "real_policy_rate"):
        if col in annual.columns:
            annual[col] = annual[col].round(4)

    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        annual.to_csv(dest, index=False)
    return annual


def fetch_india_monthly(
    out_path: Path | str | None = None,
    start_year: int = 2013,
    end_year: int = 2025,
) -> pd.DataFrame:
    cpi_map = {
        "General-Overall": "cpi_general",
        "Consumer Food Price-Overall": "cpi_food",
        "Fuel and Light-Overall": "cpi_fuel",
        "Housing-Overall": "cpi_housing",
        "Miscellaneous-Overall": "cpi_misc",
    }
    month_to_num = {
        "January": 1, "February": 2, "March": 3, "April": 4, "May": 5, "June": 6,
        "July": 7, "August": 8, "September": 9, "October": 10, "November": 11, "December": 12,
    }
    cpi_by_ym: dict[tuple[int, int], dict[str, Any]] = {}
    iip_by_ym: dict[tuple[int, int], dict[str, Any]] = {}

    for yr in range(start_year, end_year + 1):
        # Paginate by year with limit=200 (2 pages/year instead of 12 monthly calls)
        page = 1
        while True:
            r_cpi = _http_get(
                "https://api.mospi.gov.in/api/cpi/getCPIIndex",
                params={"base_year": "2012", "year": yr, "sector_code": 3, "state_code": 99, "limit": 200, "page": page},
                timeout=30,
            ).json()
            data = r_cpi.get("data", [])
            for item in data:
                sg = str(item.get("subgroup", "")).strip()
                m_num = month_to_num.get(str(item.get("month", "")).strip())
                if sg in cpi_map and m_num is not None:
                    key = (yr, m_num)
                    rec = cpi_by_ym.setdefault(key, {"year": yr, "month": m_num})
                    prefix = cpi_map[sg]
                    rec[f"{prefix}_idx"] = pd.to_numeric(item.get("index"), errors="coerce")
                    rec[f"{prefix}_infl"] = pd.to_numeric(item.get("inflation"), errors="coerce")
            meta = r_cpi.get("meta_data", {})
            if page >= int(meta.get("totalPages", 1)) or not data:
                break
            page += 1

        page = 1
        while True:
            r_iip = _http_get(
                "https://api.mospi.gov.in/api/iip/getIIPMonthly",
                params={"base_year": "2011-12", "year": yr, "limit": 200, "page": page},
                timeout=30,
            ).json()
            data = r_iip.get("data", [])
            for item in data:
                if item.get("sub_category"):
                    continue
                cat = str(item.get("category", "")).strip()
                m_num = month_to_num.get(str(item.get("month", "")).strip())
                if cat in ("General", "Manufacturing", "Mining", "Electricity") and m_num is not None:
                    key = (yr, m_num)
                    irec = iip_by_ym.setdefault(key, {"year": yr, "month": m_num})
                    ckey = cat.lower()
                    irec[f"iip_{ckey}_idx"] = pd.to_numeric(item.get("index"), errors="coerce")
                    irec[f"iip_{ckey}_growth"] = pd.to_numeric(item.get("growth_rate"), errors="coerce")
            meta = r_iip.get("meta_data", {})
            if page >= int(meta.get("totalPages", 1)) or not data:
                break
            page += 1

    cpi_rows = list(cpi_by_ym.values())
    iip_rows = list(iip_by_ym.values())

    df_cpi = pd.DataFrame(cpi_rows)
    df_iip = pd.DataFrame(iip_rows)
    df = df_cpi.merge(df_iip, on=["year", "month"], how="outer") if not df_iip.empty else df_cpi
    df["period_str"] = df["year"].astype(str) + "-" + df["month"].astype(str).str.zfill(2)

    # Pull RBI policy rate from BIS
    r_bis = _http_get(
        "https://stats.bis.org/api/v2/data/dataflow/BIS/WS_CBPOL/1.0/M.IN",
        params={"startPeriod": f"{start_year}-01", "endPeriod": f"{end_year}-12", "format": "csv"},
        timeout=30,
    )
    bis_df = pd.read_csv(io.StringIO(r_bis.text))
    bis_df["period_str"] = bis_df["TIME_PERIOD"].astype(str)
    bis_df["repo_rate"] = pd.to_numeric(bis_df["OBS_VALUE"], errors="coerce")
    df = df.merge(bis_df[["period_str", "repo_rate"]], on="period_str", how="left")

    df = df.sort_values(["year", "month"]).reset_index(drop=True)
    df["lag_cpi_general_infl"] = df["cpi_general_infl"].shift(1)
    df["lag_cpi_food_infl"] = df["cpi_food_infl"].shift(1)
    df["lag_repo_rate"] = df["repo_rate"].shift(1)
    df["d_repo_rate"] = df["repo_rate"].diff()
    df["d_cpi_general_infl"] = df["cpi_general_infl"].diff()
    df["regime"] = np.where(
        df["year"] < 2016,
        "pre_it_2013_2015",
        np.where(df["year"] < 2020, "it_2016_2019", "post_2020_2025"),
    )
    df["time_index"] = df["year"] + (df["month"] - 1) / 12.0

    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(dest, index=False)
    return df


def load_bis_policy_rates(path: Path | str | None = None) -> pd.DataFrame:
    src = Path(path) if path else DATA_DIR / "bis_policy_rates.csv"
    if not src.exists():
        raise FileNotFoundError(f"BIS policy rates snapshot not found at {src}. Run `constance fetch --dataset bis`.")
    return pd.read_csv(src)


def load_india_monthly(path: Path | str | None = None) -> pd.DataFrame:
    src = Path(path) if path else DATA_DIR / "india_monthly.csv"
    if not src.exists():
        raise FileNotFoundError(f"India monthly snapshot not found at {src}. Run `constance fetch --dataset india_monthly`.")
    return pd.read_csv(src)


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


def load_us_counties(path: Path | str | None = None) -> pd.DataFrame:
    src = Path(path) if path else DATA_DIR / "us_counties.csv"
    if not src.exists():
        raise FileNotFoundError(f"US counties snapshot not found at {src}. Run `constance fetch --dataset us`.")
    return pd.read_csv(src)


def load_eu_nuts3(path: Path | str | None = None) -> pd.DataFrame:
    src = Path(path) if path else DATA_DIR / "eu_nuts3.csv"
    if not src.exists():
        raise FileNotFoundError(f"EU NUTS-3 snapshot not found at {src}. Run `constance fetch --dataset eu`.")
    return pd.read_csv(src)


def load_india_rebase_gva(path: Path | str | None = None) -> pd.DataFrame:
    src = Path(path) if path else DATA_DIR / "india_rebase_gva.csv"
    if not src.exists():
        raise FileNotFoundError(f"India rebase GVA snapshot not found at {src}. Run `constance fetch --dataset rebase`.")
    return pd.read_csv(src)


def fetch_bis_credit_gap(
    out_path: Path | str | None = None,
    world_panel_path: Path | str | None = None,
    start_period: str = "1990-Q1",
) -> pd.DataFrame:
    r = _http_get(
        "https://stats.bis.org/api/v2/data/dataflow/BIS/WS_CREDIT_GAP/1.0/Q..P.A.C",
        params={"startPeriod": start_period, "format": "csv"},
        timeout=45,
    )
    raw = pd.read_csv(io.StringIO(r.text))
    raw["bis_area"] = raw["BORROWERS_CTY"].astype(str)
    raw["credit_gap"] = pd.to_numeric(raw["OBS_VALUE"], errors="coerce")
    raw["time_period"] = raw["TIME_PERIOD"].astype(str)
    raw["year"] = pd.to_numeric(raw["time_period"].str.slice(0, 4), errors="coerce").astype("Int64")
    raw["quarter"] = pd.to_numeric(raw["time_period"].str.slice(6, 7), errors="coerce").astype("Int64")
    df = raw[["bis_area", "time_period", "year", "quarter", "credit_gap"]].dropna(subset=["year", "quarter", "credit_gap"]).copy()
    df["year"] = df["year"].astype(int)
    df["quarter"] = df["quarter"].astype(int)
    df["iso3"] = df["bis_area"].map(BIS_TO_ISO3)
    df["econ_group"] = np.where(df["bis_area"].isin(BIS_AE_CODES), "AE", "EM")
    # Annualized snapshot (Q4 or latest quarter) joined with WB growth/inflation for credit-cycle laws.
    df = df.sort_values(["bis_area", "year", "quarter"]).reset_index(drop=True)
    df["lag_credit_gap"] = df.groupby("bis_area")["credit_gap"].shift(4)
    df["d_credit_gap_yoy"] = df["credit_gap"] - df["lag_credit_gap"]
    df["time_index"] = df["year"] + (df["quarter"] - 1) / 4.0
    df["era"] = np.where(df["year"] < 2008, "pre_2008", np.where(df["year"] < 2020, "2008_2019", "2020_2025"))

    wp_src = Path(world_panel_path) if world_panel_path else DATA_DIR / "world_panel.csv"
    if wp_src.exists():
        wp = pd.read_csv(wp_src, usecols=["iso3", "year", "gdp_growth", "inflation", "real_rate"])
        wp = wp.rename(columns={"gdp_growth": "wb_gdp_growth", "inflation": "wb_inflation", "real_rate": "wb_real_rate"})
        df = df.merge(wp, on=["iso3", "year"], how="left")
        df = df.sort_values(["bis_area", "year", "quarter"]).reset_index(drop=True)
        # Forward 1-year GDP growth aligns Q4 credit boom with next year's macro outcome.
        wp_next = wp.copy()
        wp_next["year"] = wp_next["year"] - 1
        wp_next = wp_next.rename(columns={"wb_gdp_growth": "fwd_gdp_growth", "wb_inflation": "fwd_inflation"})
        df = df.merge(wp_next[["iso3", "year", "fwd_gdp_growth", "fwd_inflation"]], on=["iso3", "year"], how="left")

    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(dest, index=False)
    return df


def fetch_bis_long_cpi(
    out_path: Path | str | None = None,
    areas: str = "IN+US+GB+DE+FR+JP+CA+AU+BR+MX+KR+ID+TR+ZA+XM",
    start_period: str = "1970-01",
) -> pd.DataFrame:
    r = _http_get(
        f"https://stats.bis.org/api/v2/data/dataflow/BIS/WS_LONG_CPI/1.0/M.{areas}",
        params={"startPeriod": start_period, "format": "csv"},
        timeout=45,
    )
    raw = pd.read_csv(io.StringIO(r.text))
    raw["bis_area"] = raw["REF_AREA"].astype(str)
    raw["time_period"] = raw["TIME_PERIOD"].astype(str)
    raw["cpi_index"] = pd.to_numeric(raw["OBS_VALUE"], errors="coerce")
    # Filter to index units (628) if multiple units appear; keep unique area-month via mean.
    if "UNIT_MEASURE" in raw.columns and "628" in set(raw["UNIT_MEASURE"].astype(str)):
        raw = raw[raw["UNIT_MEASURE"].astype(str) == "628"]
    df = raw.groupby(["bis_area", "time_period"], as_index=False)["cpi_index"].mean()
    df["year"] = df["time_period"].str.slice(0, 4).astype(int)
    df["month"] = df["time_period"].str.slice(5, 7).astype(int)
    df = df.sort_values(["bis_area", "year", "month"]).reset_index(drop=True)
    df["cpi_yoy"] = df.groupby("bis_area")["cpi_index"].pct_change(12, fill_method=None) * 100.0
    df["lag_cpi_yoy"] = df.groupby("bis_area")["cpi_yoy"].shift(1)
    df["lag12_cpi_yoy"] = df.groupby("bis_area")["cpi_yoy"].shift(12)
    df["d_cpi_yoy"] = df["cpi_yoy"] - df["lag_cpi_yoy"]
    df["econ_group"] = np.where(df["bis_area"].isin(BIS_AE_CODES), "AE", "EM")
    df["time_index"] = df["year"] + (df["month"] - 1) / 12.0
    df["era"] = np.select(
        [df["year"] < 1985, df["year"] < 2000, df["year"] < 2008, df["year"] < 2020],
        ["1970_1984", "1985_1999", "2000_2007", "2008_2019"],
        default="2020_2025",
    )
    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(dest, index=False)
    return df


def fetch_bis_eer_panel(
    out_path: Path | str | None = None,
    long_cpi_path: Path | str | None = None,
    start_period: str = "1994-01",
) -> pd.DataFrame:
    r = _http_get(
        "https://stats.bis.org/api/v2/data/dataflow/BIS/WS_EER/1.0/M.N.B.",
        params={"startPeriod": start_period, "format": "csv"},
        timeout=45,
    )
    raw = pd.read_csv(io.StringIO(r.text))
    raw["bis_area"] = raw["REF_AREA"].astype(str)
    raw["time_period"] = raw["TIME_PERIOD"].astype(str)
    raw["neer_index"] = pd.to_numeric(raw["OBS_VALUE"], errors="coerce")
    df = raw.groupby(["bis_area", "time_period"], as_index=False)["neer_index"].mean()
    df["year"] = df["time_period"].str.slice(0, 4).astype(int)
    df["month"] = df["time_period"].str.slice(5, 7).astype(int)
    df = df.sort_values(["bis_area", "year", "month"]).reset_index(drop=True)
    # Positive neer_dep_yoy means currency depreciation (falling NEER) to read ERPT directly.
    df["neer_yoy"] = df.groupby("bis_area")["neer_index"].pct_change(12, fill_method=None) * 100.0
    df["fx_dep_yoy"] = -df["neer_yoy"]
    df["lag_fx_dep_yoy"] = df.groupby("bis_area")["fx_dep_yoy"].shift(3)
    df["econ_group"] = np.where(df["bis_area"].isin(BIS_AE_CODES), "AE", "EM")
    df["time_index"] = df["year"] + (df["month"] - 1) / 12.0
    df["era"] = np.where(df["year"] < 2008, "pre_2008", np.where(df["year"] < 2020, "2008_2019", "2020_2025"))

    cpi_src = Path(long_cpi_path) if long_cpi_path else DATA_DIR / "bis_long_cpi.csv"
    if cpi_src.exists():
        cpi = pd.read_csv(cpi_src, usecols=["bis_area", "time_period", "cpi_yoy", "lag_cpi_yoy"])
        df = df.merge(cpi, on=["bis_area", "time_period"], how="inner")

    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(dest, index=False)
    return df


def fetch_owid_co2(
    out_path: Path | str | None = None,
    world_panel_path: Path | str | None = None,
    start_year: int = 1960,
) -> pd.DataFrame:
    r = _http_get(
        "https://raw.githubusercontent.com/owid/co2-data/master/owid-co2-data.csv",
        timeout=60,
    )
    usecols = [
        "iso_code", "country", "year", "population", "gdp", "co2",
        "co2_per_capita", "co2_per_gdp", "energy_per_capita", "energy_per_gdp",
    ]
    raw = pd.read_csv(io.StringIO(r.text), usecols=usecols)
    df = raw[raw["iso_code"].notna() & (raw["iso_code"].astype(str).str.len() == 3) & (raw["year"] >= start_year)].copy()
    df = df.rename(columns={"iso_code": "iso3"})
    df["gdp_pc"] = np.where(df["population"] > 0, df["gdp"] / df["population"], np.nan)
    df["log_gdp_pc"] = np.log(np.where(df["gdp_pc"] > 0, df["gdp_pc"], np.nan))
    df["log_co2_pc"] = np.log(np.where(df["co2_per_capita"] > 0, df["co2_per_capita"], np.nan))
    df["log_gdp_pc_sq"] = df["log_gdp_pc"] ** 2
    df = df.sort_values(["iso3", "year"]).reset_index(drop=True)
    df["d_log_gdp_pc"] = df.groupby("iso3")["log_gdp_pc"].diff() * 100.0
    df["d_log_co2_pc"] = df.groupby("iso3")["log_co2_pc"].diff() * 100.0
    df["period"] = np.select(
        [df["year"] < 1990, df["year"] < 2005, df["year"] < 2016],
        ["1960-1989", "1990-2004", "2005-2015"],
        default="2016-2025",
    )

    wp_src = Path(world_panel_path) if world_panel_path else DATA_DIR / "world_panel.csv"
    if wp_src.exists():
        meta = pd.read_csv(wp_src, usecols=["iso3", "income_group"]).drop_duplicates("iso3")
        df = df.merge(meta, on="iso3", how="left")
    else:
        df["income_group"] = "All"

    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(dest, index=False)
    return df


def fetch_us_county_income(
    out_path: Path | str | None = None,
    step_years: int = 5,
) -> pd.DataFrame:
    """US BEA CAINC1 county personal income & population on 5-year convergence waves (1970-2025)."""
    r = _http_get("https://apps.bea.gov/regional/zip/CAINC1.zip", timeout=60)
    zf = zipfile.ZipFile(io.BytesIO(r.content))
    target_csv = next(n for n in zf.namelist() if "ALL_AREAS" in n and n.endswith(".csv"))
    raw = pd.read_csv(zf.open(target_csv), encoding="latin-1", low_memory=False)
    raw["GeoFIPS"] = raw["GeoFIPS"].astype(str).str.strip().str.strip('"')
    raw["LineCode"] = pd.to_numeric(raw["LineCode"], errors="coerce")
    # Keep county rows only (exclude national/state aggregates ending in '000').
    raw = raw[~raw["GeoFIPS"].str.endswith("000") & raw["LineCode"].isin([1, 2, 3])].copy()
    yr_cols = [c for c in raw.columns if c.isdigit() and int(c) >= 1970 and (int(c) - 1970) % step_years == 0]
    melted = raw.melt(
        id_vars=["GeoFIPS", "GeoName", "Region", "LineCode"],
        value_vars=yr_cols,
        var_name="year",
        value_name="val",
    )
    melted["year"] = melted["year"].astype(int)
    melted["val"] = pd.to_numeric(melted["val"], errors="coerce")
    piv = melted.pivot_table(index=["GeoFIPS", "GeoName", "Region", "year"], columns="LineCode", values="val", aggfunc="first").reset_index()
    piv = piv.rename(columns={1: "personal_income_k", 2: "population", 3: "pc_income"})
    piv = piv.sort_values(["GeoFIPS", "year"]).reset_index(drop=True)
    piv["log_pc_income"] = np.log(np.where(piv["pc_income"] > 0, piv["pc_income"], np.nan))
    piv["log_population"] = np.log(np.where(piv["population"] > 0, piv["population"], np.nan))
    piv["lag_log_pc_income"] = piv.groupby("GeoFIPS")["log_pc_income"].shift(1)
    piv["income_growth_ann"] = ((piv["log_pc_income"] - piv["lag_log_pc_income"]) / step_years) * 100.0
    piv["lag_income_growth"] = piv.groupby("GeoFIPS")["income_growth_ann"].shift(1)
    piv["period"] = np.select(
        [piv["year"] <= 1985, piv["year"] <= 2000, piv["year"] <= 2015],
        ["1970-1985", "1990-2000", "2005-2015"],
        default="2020-2025",
    )
    region_map = {1: "NewEngland", 2: "Mideast", 3: "GreatLakes", 4: "Plains", 5: "Southeast", 6: "Southwest", 7: "RockyMtn", 8: "FarWest"}
    piv["region_name"] = pd.to_numeric(piv["Region"], errors="coerce").map(region_map).fillna("Other")
    piv = piv.dropna(subset=["pc_income", "population"])
    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        piv.to_csv(dest, index=False)
    return piv


def load_bis_credit_gap(path: Path | str | None = None) -> pd.DataFrame:
    src = Path(path) if path else DATA_DIR / "bis_credit_gap.csv"
    if not src.exists():
        raise FileNotFoundError(f"BIS credit gap snapshot not found at {src}.")
    return pd.read_csv(src)


def load_bis_long_cpi(path: Path | str | None = None) -> pd.DataFrame:
    src = Path(path) if path else DATA_DIR / "bis_long_cpi.csv"
    if not src.exists():
        raise FileNotFoundError(f"BIS long CPI snapshot not found at {src}.")
    return pd.read_csv(src)


def load_bis_eer_panel(path: Path | str | None = None) -> pd.DataFrame:
    src = Path(path) if path else DATA_DIR / "bis_eer_panel.csv"
    if not src.exists():
        raise FileNotFoundError(f"BIS EER snapshot not found at {src}.")
    return pd.read_csv(src)


def load_owid_co2(path: Path | str | None = None) -> pd.DataFrame:
    src = Path(path) if path else DATA_DIR / "owid_co2_panel.csv"
    if not src.exists():
        raise FileNotFoundError(f"OWID CO2 snapshot not found at {src}.")
    return pd.read_csv(src)


def load_us_county_income(path: Path | str | None = None) -> pd.DataFrame:
    src = Path(path) if path else DATA_DIR / "us_county_income.csv"
    if not src.exists():
        raise FileNotFoundError(f"US county income snapshot not found at {src}.")
    return pd.read_csv(src)


def fetch_bis_dsr(
    out_path: Path | str | None = None,
    world_panel_path: Path | str | None = None,
    start_period: str = "1999",
) -> pd.DataFrame:
    """BIS Debt Service Ratios (private, household, non-financial corporate) joined with WB macro."""
    r = _http_get(
        "https://stats.bis.org/api/v2/data/dataflow/BIS/WS_DSR/1.0/Q..P+H+N",
        params={"startPeriod": start_period, "format": "csv"},
        timeout=45,
    )
    raw = pd.read_csv(io.StringIO(r.text))
    raw["bis_area"] = raw["BORROWERS_CTY"].astype(str)
    raw["sector"] = raw["DSR_BORROWERS"].astype(str).map({"P": "dsr_private", "H": "dsr_household", "N": "dsr_nfc"})
    raw["value"] = pd.to_numeric(raw["OBS_VALUE"], errors="coerce")
    raw["time_period"] = raw["TIME_PERIOD"].astype(str)
    raw["year"] = pd.to_numeric(raw["time_period"].str.slice(0, 4), errors="coerce").astype("Int64")
    raw["quarter"] = pd.to_numeric(raw["time_period"].str.slice(6, 7), errors="coerce").astype("Int64")
    piv = raw.dropna(subset=["year", "quarter", "sector", "value"]).pivot_table(
        index=["bis_area", "time_period", "year", "quarter"],
        columns="sector",
        values="value",
        aggfunc="mean",
    ).reset_index()
    piv["year"] = piv["year"].astype(int)
    piv["quarter"] = piv["quarter"].astype(int)
    piv["iso3"] = piv["bis_area"].map(BIS_TO_ISO3)
    piv["econ_group"] = np.where(piv["bis_area"].isin(BIS_AE_CODES), "AE", "EM")
    piv["time_index"] = piv["year"] + (piv["quarter"] - 1) / 4.0
    piv["era"] = np.where(piv["year"] < 2008, "pre_2008", np.where(piv["year"] < 2020, "2008_2019", "2020_2026"))
    piv = piv.sort_values(["bis_area", "year", "quarter"]).reset_index(drop=True)
    for col in ("dsr_private", "dsr_household", "dsr_nfc"):
        if col in piv.columns:
            piv[f"lag_{col}"] = piv.groupby("bis_area")[col].shift(4)
            piv[f"d_{col}_yoy"] = piv[col] - piv[f"lag_{col}"]

    wp_src = Path(world_panel_path) if world_panel_path else DATA_DIR / "world_panel.csv"
    if wp_src.exists():
        wp = pd.read_csv(wp_src, usecols=["iso3", "year", "gdp_growth", "inflation", "real_rate", "investment_gdp"])
        wp = wp.rename(columns={
            "gdp_growth": "wb_gdp_growth",
            "inflation": "wb_inflation",
            "real_rate": "wb_real_rate",
            "investment_gdp": "wb_investment_gdp",
        })
        piv = piv.merge(wp, on=["iso3", "year"], how="left")
        wp_next = wp[["iso3", "year", "wb_gdp_growth", "wb_inflation"]].copy()
        wp_next["year"] = wp_next["year"] - 1
        wp_next = wp_next.rename(columns={"wb_gdp_growth": "fwd_gdp_growth", "wb_inflation": "fwd_inflation"})
        piv = piv.merge(wp_next, on=["iso3", "year"], how="left")

    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        piv.to_csv(dest, index=False)
    return piv


def fetch_eu_hicp(
    out_path: Path | str | None = None,
    start_period: str = "1997",
) -> pd.DataFrame:
    """Eurostat annual HICP decomposition: headline (CP00), food, energy, and core."""
    r = _http_get(
        "https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1/data/prc_hicp_aind/A.RCH_A_AVG.CP00+FOOD+NRG+TOT_X_NRG_FOOD.",
        params={"format": "SDMX-CSV", "startPeriod": start_period},
        timeout=45,
    )
    raw = pd.read_csv(io.StringIO(r.text))
    raw["year"] = pd.to_numeric(raw["TIME_PERIOD"], errors="coerce").astype("Int64")
    raw["val"] = pd.to_numeric(raw["OBS_VALUE"], errors="coerce")
    col_map = {"CP00": "hicp_all", "FOOD": "hicp_food", "NRG": "hicp_energy", "TOT_X_NRG_FOOD": "hicp_core"}
    raw["comp"] = raw["coicop"].astype(str).map(col_map)
    piv = raw.dropna(subset=["year", "geo", "comp", "val"]).pivot_table(
        index=["geo", "year"],
        columns="comp",
        values="val",
        aggfunc="mean",
    ).reset_index()
    piv["year"] = piv["year"].astype(int)
    # Exclude multi-country EU/EA aggregate rows when classifying member regions
    euro_core = {"DE", "FR", "IT", "ES", "NL", "BE", "AT", "FI", "IE", "PT", "LU", "EL"}
    nordic = {"SE", "DK", "NO", "IS", "FI"}
    cee = {"PL", "CZ", "HU", "RO", "BG", "SK", "SI", "HR", "EE", "LV", "LT"}
    piv = piv[~piv["geo"].isin({"EA", "EA19", "EA20", "EU", "EU27_2020", "EU28", "EEA"})].copy()
    piv["eu_group"] = np.where(
        piv["geo"].isin(cee), "CEE",
        np.where(piv["geo"].isin(nordic), "Nordic", np.where(piv["geo"].isin(euro_core), "EuroCore", "Other")),
    )
    piv["era"] = np.where(piv["year"] < 2008, "1997_2007", np.where(piv["year"] < 2020, "2008_2019", "2020_2026"))
    piv = piv.sort_values(["geo", "year"]).reset_index(drop=True)
    for col in ("hicp_all", "hicp_core", "hicp_food", "hicp_energy"):
        if col in piv.columns:
            piv[f"lag_{col}"] = piv.groupby("geo")[col].shift(1)
            piv[f"d_{col}"] = piv[col] - piv[f"lag_{col}"]
    piv["energy_minus_core"] = piv["hicp_energy"] - piv["hicp_core"]
    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        piv.to_csv(dest, index=False)
    return piv


def _extract_rtdsm_growth(code: str, prefix: str) -> pd.DataFrame:
    """Download a Philadelphia Fed RTDSM Excel triangle and compute within-vintage annualized QoQ growth."""
    url = f"https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/real-time-data/data-files/xlsx/{code}.xlsx"
    r = _http_get(url, timeout=45)
    df = pd.read_excel(io.BytesIO(r.content))
    date_col = df.columns[0]
    dates = df[date_col].astype(str).str.strip()
    vcols = list(df.columns[1:])
    mat = df[vcols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)

    rows = []
    n_t, n_v = mat.shape
    for i in range(1, n_t):
        d_str = dates.iloc[i]
        if ":Q" not in d_str:
            continue
        yr = int(d_str.split(":Q")[0])
        qr = int(d_str.split(":Q")[1])
        # Find first vintage column where both row i and row i-1 are finite and positive
        valid_v = np.where(np.isfinite(mat[i]) & np.isfinite(mat[i - 1]) & (mat[i] > 0) & (mat[i - 1] > 0))[0]
        if len(valid_v) == 0:
            continue
        v0 = int(valid_v[0])
        v1 = min(v0 + 4, n_v - 1)
        vf = int(valid_v[-1])

        def _ann_qoq(v_idx: int) -> float | None:
            if not (np.isfinite(mat[i, v_idx]) and np.isfinite(mat[i - 1, v_idx]) and mat[i - 1, v_idx] > 0 and mat[i, v_idx] > 0):
                return None
            return float(((mat[i, v_idx] / mat[i - 1, v_idx]) ** 4 - 1.0) * 100.0)

        g_first = _ann_qoq(v0)
        g_1yr = _ann_qoq(v1)
        g_final = _ann_qoq(vf)
        rows.append({
            "date": d_str,
            "year": yr,
            "quarter": qr,
            "time_index": round(yr + (qr - 1) / 4.0, 2),
            f"{prefix}_first": round(g_first, 4) if g_first is not None else np.nan,
            f"{prefix}_1yr": round(g_1yr, 4) if g_1yr is not None else np.nan,
            f"{prefix}_final": round(g_final, 4) if g_final is not None else np.nan,
        })
    out = pd.DataFrame(rows)
    out[f"{prefix}_rev"] = out[f"{prefix}_final"] - out[f"{prefix}_first"]
    out[f"{prefix}_rev_1yr"] = out[f"{prefix}_1yr"] - out[f"{prefix}_first"]
    out[f"lag_{prefix}_first"] = out[f"{prefix}_first"].shift(1)
    out[f"lag_{prefix}_final"] = out[f"{prefix}_final"].shift(1)
    return out


def fetch_rtdsm_vintages(out_path: Path | str | None = None) -> pd.DataFrame:
    """Philadelphia Fed Real-Time Data Set for Macroeconomists (US GDP, deflator, consumption)."""
    gdp = _extract_rtdsm_growth("ROUTPUTQvQd", "gdp_qoq")
    defl = _extract_rtdsm_growth("PQvQd", "defl_qoq")
    cons = _extract_rtdsm_growth("RCONQvQd", "cons_qoq")
    merged = gdp.merge(defl.drop(columns=["year", "quarter", "time_index"]), on="date", how="outer")
    merged = merged.merge(cons.drop(columns=["year", "quarter", "time_index"]), on="date", how="outer")
    merged = merged[merged["year"] >= 1966].sort_values(["year", "quarter"]).reset_index(drop=True)
    merged["period"] = np.select(
        [merged["year"] < 1985, merged["year"] < 2008, merged["year"] < 2020],
        ["1966-1984", "1985-2007", "2008-2019"],
        default="2020-2026",
    )
    merged["is_extreme"] = np.where(merged["gdp_qoq_final"].abs() > 8.0, "tail", "normal")
    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        merged.to_csv(dest, index=False)
    return merged


def load_bis_dsr(path: Path | str | None = None) -> pd.DataFrame:
    src = Path(path) if path else DATA_DIR / "bis_dsr.csv"
    if not src.exists():
        raise FileNotFoundError(f"BIS DSR snapshot not found at {src}.")
    return pd.read_csv(src)


def load_eu_hicp(path: Path | str | None = None) -> pd.DataFrame:
    src = Path(path) if path else DATA_DIR / "eu_hicp.csv"
    if not src.exists():
        raise FileNotFoundError(f"Eurostat HICP snapshot not found at {src}.")
    return pd.read_csv(src)


def load_rtdsm_vintages(path: Path | str | None = None) -> pd.DataFrame:
    src = Path(path) if path else DATA_DIR / "rtdsm_vintages.csv"
    if not src.exists():
        raise FileNotFoundError(f"Philadelphia Fed RTDSM snapshot not found at {src}.")
    return pd.read_csv(src)


JST_XLSX_URL = "https://www.macrohistory.net/app/download/9834512569/JSTdatasetR6.xlsx"
BIS_SPP_URL = "https://stats.bis.org/api/v2/data/dataflow/BIS/WS_SPP/1.0/Q..R.628?format=csv&startPeriod=1970-Q1"
BIS_TC_URL = "https://stats.bis.org/api/v2/data/dataflow/BIS/WS_TC/2.0/Q..P.A.M.770.A?format=csv&startPeriod=1970-Q1"
WB_PINK_XLSX_URL = "https://thedocs.worldbank.org/en/doc/5d903e848db1d1b83e0ec8f744e55570-0350012021/related/CMO-Historical-Data-Monthly.xlsx"

_BIS_AE_SET = {
    "AU", "AT", "BE", "CA", "CH", "DE", "DK", "ES", "FI", "FR", "GB", "GR",
    "IE", "IS", "IT", "JP", "LU", "NL", "NO", "NZ", "PT", "SE", "US",
}


def fetch_jst_macrohistory(out_path: Path | str | None = None) -> pd.DataFrame:
    """Jorda-Schularick-Taylor Macrohistory DB R6 (1870-2020, 18 advanced economies)."""
    raw = _http_get(JST_XLSX_URL, timeout=60).content
    df = pd.read_excel(io.BytesIO(raw), sheet_name="Sheet1")
    keep = [
        "year", "country", "iso", "pop", "rgdpbarro", "rconsbarro", "gdp", "iy", "cpi",
        "ca", "imports", "exports", "narrowm", "money", "stir", "ltrate", "hpnom",
        "unemp", "wage", "debtgdp", "revenue", "expenditure", "xrusd", "tloans",
        "tmort", "thh", "tbus", "crisisJST", "peg", "peg_strict", "JSTtrilemmaIV",
        "eq_tr", "housing_tr", "bond_tr", "bill_rate", "risky_tr", "safe_tr",
    ]
    out = df[[c for c in keep if c in df.columns]].copy()
    out = out.sort_values(["iso", "year"]).reset_index(drop=True)
    g = out.groupby("iso", sort=False)

    def _pct(col: str) -> pd.Series:
        prev = g[col].shift(1)
        return np.where((prev > 0) & (out[col] > 0), (out[col] / prev - 1.0) * 100.0, np.nan)

    out["gdp_growth"] = pd.Series(_pct("rgdpbarro"), index=out.index)
    out["cons_growth"] = pd.Series(_pct("rconsbarro"), index=out.index)
    out["inflation"] = pd.Series(_pct("cpi"), index=out.index)
    out["money_growth"] = pd.Series(_pct("money"), index=out.index)
    out["credit_growth"] = pd.Series(_pct("tloans"), index=out.index)
    out["mortgage_growth"] = pd.Series(_pct("tmort"), index=out.index)
    out["wage_growth"] = pd.Series(_pct("wage"), index=out.index)
    out["hpnom_growth"] = pd.Series(_pct("hpnom"), index=out.index)
    out["real_hp_growth"] = out["hpnom_growth"] - out["inflation"]
    out["fx_dep"] = pd.Series(_pct("xrusd"), index=out.index)
    out["term_spread"] = out["ltrate"] - out["stir"]
    out["real_stir"] = out["stir"] - out["inflation"]
    out["real_ltrate"] = out["ltrate"] - out["inflation"]
    out["fiscal_balance_gdp"] = (out["revenue"] - out["expenditure"]) / out["gdp"].replace(0, np.nan) * 100.0
    out["ca_gdp"] = out["ca"] / out["gdp"].replace(0, np.nan) * 100.0
    out["credit_gdp"] = out["tloans"] / out["gdp"].replace(0, np.nan) * 100.0
    out["mortgage_gdp"] = out["tmort"] / out["gdp"].replace(0, np.nan) * 100.0
    out["trade_openness"] = (out["imports"] + out["exports"]) / out["gdp"].replace(0, np.nan) * 100.0
    out["iy_pct"] = out["iy"] * 100.0
    out["d_unemp"] = g["unemp"].diff()
    out["d_inflation"] = g["inflation"].diff()
    out["d_debtgdp"] = g["debtgdp"].diff()
    out["d_credit_gdp"] = g["credit_gdp"].diff()
    out["excess_money_growth"] = out["money_growth"] - out["gdp_growth"]
    out["r_minus_g"] = out["real_ltrate"] - out["gdp_growth"]
    out["risk_premium"] = (out["risky_tr"] - out["safe_tr"]) * 100.0
    out["lag_inflation"] = g["inflation"].shift(1)
    out["lag_gdp_growth"] = g["gdp_growth"].shift(1)
    out["lag_stir"] = g["stir"].shift(1)
    out["lag_debtgdp"] = g["debtgdp"].shift(1)
    out["lag_credit_growth"] = g["credit_growth"].shift(1)
    out["lag_real_hp_growth"] = g["real_hp_growth"].shift(1)
    out["fwd_gdp_growth"] = g["gdp_growth"].shift(-1)
    out["fwd_inflation"] = g["inflation"].shift(-1)
    out["fwd_crisis"] = g["crisisJST"].shift(-1)
    out["era"] = np.select(
        [out["year"] <= 1913, out["year"] <= 1945, out["year"] <= 1971, out["year"] <= 2007],
        ["gold_standard", "interwar", "bretton_woods", "post_bw_great_mod"],
        default="post_gfc",
    )
    out["peg_regime"] = np.where(out["peg"] == 1, "peg", "float")
    out["log_rgdp"] = np.where(out["rgdpbarro"] > 0, np.log(out["rgdpbarro"]), np.nan)
    out["lag_log_rgdp"] = g["log_rgdp"].shift(1)
    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(dest, index=False)
    return out


def fetch_bis_property_prices(out_path: Path | str | None = None, world_panel_path: Path | str | None = None) -> pd.DataFrame:
    """BIS WS_SPP real residential property price indices (1970-2026, 61 economies)."""
    raw = _http_get(BIS_SPP_URL, timeout=60).content
    df = pd.read_csv(io.BytesIO(raw))
    out = pd.DataFrame({
        "bis_area": df["REF_AREA"].astype(str),
        "time_period": df["TIME_PERIOD"].astype(str),
        "real_hpp_idx": pd.to_numeric(df["OBS_VALUE"], errors="coerce"),
    }).dropna(subset=["real_hpp_idx"])
    out["year"] = out["time_period"].str.slice(0, 4).astype(int)
    out["quarter"] = out["time_period"].str.extract(r"Q(\d)").astype(int)
    out["time_index"] = out["year"] + (out["quarter"] - 1) / 4.0
    out["econ_group"] = np.where(out["bis_area"].isin(_BIS_AE_SET), "AE", "EM")
    out["era"] = np.select(
        [out["year"] < 1995, out["year"] < 2008, out["year"] < 2020],
        ["pre_1995", "1995_2007", "2008_2019"],
        default="2020_2026",
    )
    out = out.sort_values(["bis_area", "year", "quarter"]).reset_index(drop=True)
    g = out.groupby("bis_area", sort=False)
    prev4 = g["real_hpp_idx"].shift(4)
    out["real_hpp_yoy"] = np.where(prev4 > 0, (out["real_hpp_idx"] / prev4 - 1.0) * 100.0, np.nan)
    out["lag_real_hpp_yoy"] = g["real_hpp_yoy"].shift(4)
    out["fwd_real_hpp_yoy"] = g["real_hpp_yoy"].shift(-4)

    out["iso3"] = out["bis_area"].map(BIS_TO_ISO3).fillna("")
    wp_src = Path(world_panel_path) if world_panel_path else DATA_DIR / "world_panel.csv"
    if wp_src.exists():
        wp = pd.read_csv(wp_src)[["iso3", "year", "gdp_growth", "inflation", "real_rate", "investment_gdp"]].rename(
            columns={"gdp_growth": "wb_gdp_growth", "inflation": "wb_inflation", "real_rate": "wb_real_rate", "investment_gdp": "wb_investment_gdp"}
        )
        out = out.merge(wp, on=["iso3", "year"], how="left")
    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(dest, index=False)
    return out


def fetch_bis_total_credit(out_path: Path | str | None = None, world_panel_path: Path | str | None = None) -> pd.DataFrame:
    """BIS WS_TC 2.0 total credit to private non-financial sector (% of GDP, 48 economies)."""
    raw = _http_get(BIS_TC_URL, timeout=60).content
    df = pd.read_csv(io.BytesIO(raw))
    out = pd.DataFrame({
        "bis_area": df["BORROWERS_CTY"].astype(str),
        "time_period": df["TIME_PERIOD"].astype(str),
        "total_credit_gdp": pd.to_numeric(df["OBS_VALUE"], errors="coerce"),
    }).dropna(subset=["total_credit_gdp"])
    out["year"] = out["time_period"].str.slice(0, 4).astype(int)
    out["quarter"] = out["time_period"].str.extract(r"Q(\d)").astype(int)
    out["time_index"] = out["year"] + (out["quarter"] - 1) / 4.0
    out["econ_group"] = np.where(out["bis_area"].isin(_BIS_AE_SET), "AE", "EM")
    out["era"] = np.select(
        [out["year"] < 1995, out["year"] < 2008, out["year"] < 2020],
        ["pre_1995", "1995_2007", "2008_2019"],
        default="2020_2026",
    )
    out = out.sort_values(["bis_area", "year", "quarter"]).reset_index(drop=True)
    g = out.groupby("bis_area", sort=False)
    out["lag_total_credit_gdp"] = g["total_credit_gdp"].shift(4)
    out["d_total_credit_yoy"] = out["total_credit_gdp"] - out["lag_total_credit_gdp"]
    out["lag_d_credit_yoy"] = g["d_total_credit_yoy"].shift(4)

    out["iso3"] = out["bis_area"].map(BIS_TO_ISO3).fillna("")
    wp_src = Path(world_panel_path) if world_panel_path else DATA_DIR / "world_panel.csv"
    if wp_src.exists():
        wp = pd.read_csv(wp_src)[["iso3", "year", "gdp_growth", "inflation", "real_rate", "current_account_gdp", "investment_gdp"]].rename(
            columns={
                "gdp_growth": "wb_gdp_growth",
                "inflation": "wb_inflation",
                "real_rate": "wb_real_rate",
                "current_account_gdp": "wb_ca_gdp",
                "investment_gdp": "wb_investment_gdp",
            }
        )
        out = out.merge(wp, on=["iso3", "year"], how="left")
    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(dest, index=False)
    return out


def fetch_wb_commodities(out_path: Path | str | None = None) -> pd.DataFrame:
    """World Bank Pink Sheet monthly commodity price indices (1960-present)."""
    raw = _http_get(WB_PINK_XLSX_URL, timeout=60).content
    df = pd.read_excel(io.BytesIO(raw), sheet_name="Monthly Indices", header=None)
    body = df.iloc[9:].copy()
    body = body[body[0].astype(str).str.match(r"^\d{4}M\d{2}$", na=False)].copy()
    out = pd.DataFrame({
        "period_str": body[0].astype(str),
        "total_idx": pd.to_numeric(body[1], errors="coerce"),
        "energy_idx": pd.to_numeric(body[2], errors="coerce"),
        "non_energy_idx": pd.to_numeric(body[3], errors="coerce"),
        "agri_idx": pd.to_numeric(body[4], errors="coerce"),
        "beverages_idx": pd.to_numeric(body[5], errors="coerce"),
        "food_idx": pd.to_numeric(body[6], errors="coerce"),
        "grains_idx": pd.to_numeric(body[8], errors="coerce"),
        "raw_mat_idx": pd.to_numeric(body[10], errors="coerce"),
        "fertilizer_idx": pd.to_numeric(body[13], errors="coerce"),
        "metals_idx": pd.to_numeric(body[14], errors="coerce"),
        "base_metals_idx": pd.to_numeric(body[15], errors="coerce"),
        "precious_idx": pd.to_numeric(body[16], errors="coerce"),
    }).reset_index(drop=True)
    out["year"] = out["period_str"].str.slice(0, 4).astype(int)
    out["month"] = out["period_str"].str.slice(5, 7).astype(int)
    out["time_index"] = out["year"] + (out["month"] - 1) / 12.0
    for c in ["total", "energy", "non_energy", "food", "grains", "fertilizer", "metals", "precious"]:
        col = f"{c}_idx"
        prev12 = out[col].shift(12)
        out[f"{c}_yoy"] = np.where(prev12 > 0, (out[col] / prev12 - 1.0) * 100.0, np.nan)
        out[f"lag_{c}_yoy"] = out[f"{c}_yoy"].shift(1)
    out["era"] = np.select(
        [out["year"] < 1985, out["year"] < 2003, out["year"] < 2015],
        ["1960_1984", "1985_2002", "2003_2014"],
        default="2015_present",
    )
    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(dest, index=False)
    return out


def load_jst_macrohistory(path: Path | str | None = None) -> pd.DataFrame:
    src = Path(path) if path else DATA_DIR / "jst_macrohistory.csv"
    if not src.exists():
        raise FileNotFoundError(f"JST Macrohistory snapshot not found at {src}.")
    return pd.read_csv(src)


def load_bis_property_prices(path: Path | str | None = None) -> pd.DataFrame:
    src = Path(path) if path else DATA_DIR / "bis_property_prices.csv"
    if not src.exists():
        raise FileNotFoundError(f"BIS property prices snapshot not found at {src}.")
    return pd.read_csv(src)


def load_bis_total_credit(path: Path | str | None = None) -> pd.DataFrame:
    src = Path(path) if path else DATA_DIR / "bis_total_credit.csv"
    if not src.exists():
        raise FileNotFoundError(f"BIS total credit snapshot not found at {src}.")
    return pd.read_csv(src)


def load_wb_commodities(path: Path | str | None = None) -> pd.DataFrame:
    src = Path(path) if path else DATA_DIR / "wb_commodities_monthly.csv"
    if not src.exists():
        raise FileNotFoundError(f"WB commodities snapshot not found at {src}.")
    return pd.read_csv(src)


UST_YIELD_URL = (
    "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
    "daily-treasury-rates.csv/{year}/all?type=daily_treasury_yield_curve&field_tdr_date_value={year}&page&_format=csv"
)


def parse_ust_yield_csv(text: str) -> pd.DataFrame:
    """Parse one US Treasury daily par yield curve CSV into standardized columns."""
    raw = pd.read_csv(io.StringIO(text))
    rename_map = {
        "Date": "date_str",
        "1 Mo": "y_1m",
        "2 Mo": "y_2m",
        "3 Mo": "y_3m",
        "6 Mo": "y_6m",
        "1 Yr": "y_1y",
        "2 Yr": "y_2y",
        "3 Yr": "y_3y",
        "5 Yr": "y_5y",
        "7 Yr": "y_7y",
        "10 Yr": "y_10y",
        "20 Yr": "y_20y",
        "30 Yr": "y_30y",
    }
    keep = [c for c in rename_map if c in raw.columns]
    df = raw[keep].rename(columns=rename_map).copy()
    for col in rename_map.values():
        if col != "date_str" and col not in df.columns:
            df[col] = np.nan
        elif col != "date_str":
            df[col] = pd.to_numeric(df[col], errors="coerce")
    dt = pd.to_datetime(df["date_str"], errors="coerce")
    df["date"] = dt.dt.strftime("%Y-%m-%d")
    df["year"] = dt.dt.year
    df["month"] = dt.dt.month
    df["time_index"] = np.round(dt.dt.year + (dt.dt.dayofyear - 1) / 365.25, 4)
    return df.dropna(subset=["date", "y_10y"])


def _finalize_ust_yields(frames: list[pd.DataFrame]) -> pd.DataFrame:
    out = pd.concat(frames, ignore_index=True).sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)
    out["slope_10y_2y"] = (out["y_10y"] - out["y_2y"]).round(4)
    out["slope_10y_3m"] = (out["y_10y"] - out["y_3m"]).round(4)
    out["slope_30y_10y"] = (out["y_30y"] - out["y_10y"]).round(4)
    out["butterfly_2_5_10"] = (2.0 * out["y_5y"] - out["y_2y"] - out["y_10y"]).round(4)
    out["d_10y"] = out["y_10y"].diff().round(4)
    out["d_2y"] = out["y_2y"].diff().round(4)
    out["d_3m"] = out["y_3m"].diff().round(4)
    out["d_30y"] = out["y_30y"].diff().round(4)
    out["d_slope_10_2"] = out["slope_10y_2y"].diff().round(4)
    out["lag_y_10y"] = out["y_10y"].shift(1).round(4)
    out["lag_slope_10y_2y"] = out["slope_10y_2y"].shift(1).round(4)
    out["fwd_d_10y_20d"] = (out["y_10y"].shift(-20) - out["y_10y"]).round(4)
    out["inverted_10_2"] = (out["slope_10y_2y"] < 0.0).astype(int)
    out["era"] = np.select(
        [out["year"] < 2009, out["year"] < 2016, out["year"] < 2022],
        ["pre_gfc", "zlb_qe", "normalization"],
        default="tightening_2022_plus",
    )
    out["regime"] = np.where(out["inverted_10_2"] == 1, "inverted", "normal")
    return out


def fetch_ust_yield_curve(
    out_path: Path | str | None = None,
    start_year: int = 2006,
    end_year: int = 2026,
) -> pd.DataFrame:
    """Fetch keyless daily US Treasury par yield curve CSVs across start_year..end_year."""
    frames: list[pd.DataFrame] = []
    for yr in range(start_year, end_year + 1):
        resp = _http_get(UST_YIELD_URL.format(year=yr), timeout=30)
        parsed = parse_ust_yield_csv(resp.text)
        if not parsed.empty:
            frames.append(parsed)
    if not frames:
        raise RuntimeError("No US Treasury yield curve rows fetched.")
    out = _finalize_ust_yields(frames)
    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(dest, index=False)
    return out


def load_ust_yield_curve(path: Path | str | None = None) -> pd.DataFrame:
    src = Path(path) if path else DATA_DIR / "ust_yield_curve.csv"
    if not src.exists():
        raise FileNotFoundError(f"US Treasury yield curve snapshot not found at {src}.")
    return pd.read_csv(src)
