from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from constance.causality import granger_network, invariant_pc_skeleton
from constance.coint import engle_granger_coint
from constance.data import (
    DATA_DIR,
    load_bis_long_cpi,
    load_india_monthly,
    load_owid_co2,
    load_world_panel,
)
from constance.did import callaway_santanna, event_study, honest_did_bounds, sun_abraham
from constance.synth import synthetic_control

# Verified IMF Finance & Development ("Inflation Targeting: Holding the Line", Hammond 2011 / Roger 2010) adoption years.
IT_ADOPTION_YEARS: dict[str, int] = {
    "NZL": 1990, "CAN": 1991, "GBR": 1992, "SWE": 1993, "AUS": 1993,
    "ISR": 1997, "CZE": 1998, "POL": 1998, "BRA": 1999, "CHL": 1999,
    "COL": 1999, "ZAF": 2000, "THA": 2000, "HUN": 2001, "MEX": 2001,
    "ISL": 2001, "KOR": 2001, "NOR": 2001, "PER": 2002, "PHL": 2002,
    "GTM": 2005, "IDN": 2005, "ROU": 2005, "GEO": 2009, "PRY": 2011,
    "UGA": 2011, "DOM": 2012, "JPN": 2013, "MDA": 2013, "IND": 2015,
    "KAZ": 2015, "RUS": 2015,
}


def run_case_studies(data_dir: Path | str | None = None) -> dict[str, Any]:
    dd = Path(data_dir) if data_dir else DATA_DIR
    wp = load_world_panel(dd / "world_panel.csv")

    # 1. Staggered DID & Event Study: Inflation Targeting adoption (1985-2025, winsorized inflation)
    did_df = wp[(wp["year"] >= 1985) & (wp["year"] <= 2025) & wp["inflation"].between(-5, 60)].copy()
    did_df["it_cohort"] = did_df["iso3"].map(IT_ADOPTION_YEARS)
    # Keep economies with decent coverage so balanced comparisons are clean.
    counts = did_df.groupby("iso3")["year"].count()
    keep_iso = counts[counts >= 25].index
    did_df = did_df[did_df["iso3"].isin(keep_iso)].copy()

    es = event_study(
        did_df,
        outcome="inflation",
        unit_col="iso3",
        time_col="year",
        cohort_col="it_cohort",
        min_lead=-5,
        max_lag=6,
    )
    sa = sun_abraham(
        did_df,
        outcome="inflation",
        unit_col="iso3",
        time_col="year",
        cohort_col="it_cohort",
        min_lead=-5,
        max_lag=6,
    )
    hd_es = honest_did_bounds(es, post_horizon=-1, alpha=0.05)
    hd_h0 = honest_did_bounds(es, post_horizon=0, alpha=0.05)
    cs = callaway_santanna(
        did_df,
        outcome="inflation",
        unit_col="iso3",
        time_col="year",
        cohort_col="it_cohort",
        control_group="not_yet_treated",
        min_group_size=2,
        n_boot=120,
        seed=42,
    )

    # 2. Synthetic Control: India's 2015 Flexible Inflation Targeting framework
    sc_df = wp[(wp["year"] >= 2005) & (wp["year"] <= 2024) & wp["inflation"].between(-2, 30)].copy()
    never_or_late = [c for c in sc_df["iso3"].unique() if c not in IT_ADOPTION_YEARS]
    synth_india = synthetic_control(
        sc_df,
        outcome="inflation",
        unit_col="iso3",
        time_col="year",
        treated_unit="IND",
        treat_time=2015,
        donor_units=never_or_late,
        run_placebo=True,
        max_placebos=30,
    )

    # 3. Directed Granger causality & invariant PC skeleton
    granger_india = None
    if (dd / "india_monthly.csv").exists():
        im = load_india_monthly(dd / "india_monthly.csv")
        granger_india = granger_network(
            im,
            variables=["repo_rate", "cpi_general_infl", "cpi_food_infl", "cpi_misc_infl", "iip_general_growth"],
            time_col="time_index",
            max_lag=3,
        )

    pc_global = invariant_pc_skeleton(
        wp[wp["inflation"].between(-10, 50) & wp["excess_money_growth"].between(-40, 100)],
        variables=["inflation", "excess_money_growth", "gdp_growth", "unemployment"],
        env_col="period",
        alpha=0.01,
    )

    # 4. Unit-root / Cointegration audit on level regressions
    coint_checks: list[dict[str, Any]] = []
    if (dd / "bis_long_cpi.csv").exists():
        lc = load_bis_long_cpi(dd / "bis_long_cpi.csv")
        for area in ("US", "IN"):
            sub = lc[lc["bis_area"] == area].sort_values("time_index").dropna(subset=["cpi_yoy", "lag_cpi_yoy"])
            if len(sub) >= 60:
                cg = engle_granger_coint(sub["cpi_yoy"].to_numpy(), sub["lag_cpi_yoy"].to_numpy())
                coint_checks.append({"name": f"{area.lower()}_cpi_persistence", **cg})

    if (dd / "india_monthly.csv").exists():
        im = load_india_monthly(dd / "india_monthly.csv").dropna(subset=["cpi_general_infl", "cpi_food_infl"])
        coint_checks.append({
            "name": "india_cpi_food",
            **engle_granger_coint(im["cpi_general_infl"].to_numpy(), im["cpi_food_infl"].to_numpy()),
        })
        im_r = load_india_monthly(dd / "india_monthly.csv").dropna(subset=["repo_rate", "cpi_general_infl"])
        coint_checks.append({
            "name": "india_repo_cpi",
            **engle_granger_coint(im_r["repo_rate"].to_numpy(), im_r["cpi_general_infl"].to_numpy()),
        })

    if (dd / "owid_co2_panel.csv").exists():
        co = load_owid_co2(dd / "owid_co2_panel.csv")
        for iso in ("IND", "USA", "CHN"):
            sub = co[co["iso3"] == iso].sort_values("year").dropna(subset=["log_co2_pc", "log_gdp_pc"])
            if len(sub) >= 35:
                coint_checks.append({
                    "name": f"ekc_{iso.lower()}",
                    **engle_granger_coint(sub["log_co2_pc"].to_numpy(), sub["log_gdp_pc"].to_numpy()),
                })

    return {
        "it_did_event_study": es,
        "it_did_sun_abraham": sa,
        "it_did_honest_did": {"avg_post": hd_es, "h0": hd_h0},
        "it_did_callaway_santanna": {k: v for k, v in cs.items() if k != "group_time"},
        "synth_india_fit": synth_india,
        "granger_india_monthly": granger_india,
        "pc_global_skeleton": pc_global,
        "cointegration": coint_checks,
    }
