from __future__ import annotations

from pathlib import Path

from constance.autolaw import discover_laws
from constance.data import load_bis_eer_panel, load_india_monthly, load_world_panel
from constance.invariance import audit_law
from constance.quantile import quantile_invariance_profile
from constance.regimes import bai_perron_breaks, state_dependent_lp


def main() -> None:
    data_dir = Path(__file__).resolve().parents[1] / "data"

    # 1. Audit India's monthly Taylor rule (RBI repo rate, 2013-2025)
    im = load_india_monthly(data_dir / "india_monthly.csv")
    audit = audit_law(
        im,
        target="repo_rate",
        predictors=["lag_repo_rate", "cpi_general_infl", "iip_general_growth"],
        env_col="regime",
        time_col="time_index",
        name="india_taylor_rule",
    )
    print(f"india_taylor_rule: verdict={audit.verdict} score={audit.autonomy_score:.2f} loeo_r2={audit.loeo_r2_mean:+.3f}")

    # 2. Bai-Perron multi-break timeline on RBI repo rule
    bp = bai_perron_breaks(im, target="repo_rate", predictors=["lag_repo_rate", "cpi_general_infl"], time_col="time_index", max_breaks=3)
    print(f"bai_perron breaks ({bp['optimal_breaks']}): {[round(x, 2) for x in bp['breaks']]}")

    # 3. AutoLaw recovers headline CPI weights from sub-indices (holdout post_2020_2025)
    disc = discover_laws(
        im,
        target="cpi_general_infl",
        predictors=["cpi_food_infl", "cpi_misc_infl", "cpi_fuel_infl"],
        env_col="regime",
        holdout_envs=["post_2020_2025"],
        max_terms=3,
    )
    best = disc["best"]
    print(f"autolaw india_cpi: {best.expression} (holdout R2={best.holdout_r2})")

    # 4. State-dependent exchange-rate passthrough IRF: AE vs EM
    ee = load_bis_eer_panel(data_dir / "bis_eer_panel.csv")
    ee = ee[ee["fx_dep_yoy"].between(-40, 60) & ee["cpi_yoy"].between(-5, 40) & ee["lag_cpi_yoy"].between(-5, 40)].copy()
    ee["is_em"] = (ee["econ_group"] == "EM").astype(float)
    irf = state_dependent_lp(
        ee, outcome="cpi_yoy", shock_col="fx_dep_yoy", state_col="is_em",
        time_col="time_index", controls=["lag_cpi_yoy"], max_horizon=6, entity_col="bis_area",
    )
    h3 = next(r for r in irf if r["h"] == 3)
    print(f"erpt h=3 months: AE={h3['state0_coef']:+.4f} vs EM={h3['state1_coef']:+.4f} (diff p={h3['diff_pvalue']:.6f})")

    # 5. Okun quantile tail profile across income groups
    wp = load_world_panel(data_dir / "world_panel.csv")
    wp_okun = wp[wp["gdp_growth"].between(-25, 25) & wp["d_unemployment"].between(-10, 10)]
    qp = quantile_invariance_profile(wp_okun, target="d_unemployment", predictors=["gdp_growth"], env_col="income_group", n_boot=10)
    print(f"okun quantile tail_instability_ratio={qp['tail_instability_ratio']:.2f}")


if __name__ == "__main__":
    main()
