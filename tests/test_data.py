from constance.data import (
    load_bis_credit_gap,
    load_bis_eer_panel,
    load_bis_long_cpi,
    load_bis_policy_rates,
    load_eu_nuts3,
    load_india_monthly,
    load_india_rebase_gva,
    load_india_states,
    load_owid_co2,
    load_us_counties,
    load_us_county_income,
    load_world_panel,
)


def test_world_panel_snapshot():
    df = load_world_panel()
    assert len(df) > 10000
    assert df["iso3"].nunique() >= 180
    assert {"inflation", "gdp_growth", "d_unemployment", "excess_money_growth", "income_group"}.issubset(df.columns)
    assert df["region"].notna().all()


def test_india_states_snapshot():
    df = load_india_states()
    assert len(df) >= 350
    assert df["state"].nunique() >= 28
    assert {"gsdp_growth", "log_gsdp", "monsoon_rain_anom_pct", "temp_anom_c", "zone"}.issubset(df.columns)
    assert df["monsoon_rain_mm"].notna().all()


def test_us_counties_snapshot():
    df = load_us_counties()
    assert len(df) > 30000
    assert df["fips"].nunique() >= 3000
    assert {"real_gdp_growth", "lag_log_real_gdp", "bea_region"}.issubset(df.columns)


def test_eu_nuts3_snapshot():
    df = load_eu_nuts3()
    assert len(df) > 10000
    assert df["geo"].nunique() >= 1000
    assert {"gdp_pc_growth", "lag_log_gdp_pc", "eu_region"}.issubset(df.columns)


def test_india_rebase_gva_snapshot():
    df = load_india_rebase_gva()
    assert set(df["base_year"].unique()) == {"2011-12", "2022-23"}
    assert {"gva_growth", "lag_gva_growth", "base_regime"}.issubset(df.columns)


def test_bis_policy_rates_snapshot():
    df = load_bis_policy_rates()
    assert len(df) >= 900
    assert df["bis_area"].nunique() >= 35
    assert {"policy_rate", "inflation", "gdp_growth", "econ_group"}.issubset(df.columns)


def test_india_monthly_snapshot():
    df = load_india_monthly()
    assert len(df) >= 140
    assert {"cpi_general_infl", "cpi_food_infl", "cpi_misc_infl", "iip_general_growth", "repo_rate"}.issubset(df.columns)


def test_extended_keyless_snapshots():
    cg = load_bis_credit_gap()
    assert len(cg) >= 4000 and {"credit_gap", "fwd_gdp_growth", "econ_group"}.issubset(cg.columns)
    lc = load_bis_long_cpi()
    assert len(lc) >= 8000 and {"cpi_yoy", "lag_cpi_yoy", "era"}.issubset(lc.columns)
    ee = load_bis_eer_panel()
    assert len(ee) >= 4000 and {"fx_dep_yoy", "cpi_yoy", "econ_group"}.issubset(ee.columns)
    co = load_owid_co2()
    assert len(co) >= 10000 and {"log_gdp_pc", "log_co2_pc", "log_gdp_pc_sq"}.issubset(co.columns)
    ui = load_us_county_income()
    assert len(ui) >= 30000 and {"log_pc_income", "income_growth_ann", "region_name"}.issubset(ui.columns)
