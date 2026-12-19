from constance.data import load_india_states, load_world_panel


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
    assert {"gsdp_growth", "monsoon_rain_anom_pct", "temp_anom_c", "zone"}.issubset(df.columns)
    assert df["monsoon_rain_mm"].notna().all()
