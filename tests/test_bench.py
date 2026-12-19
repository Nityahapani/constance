from constance.bench import run_real_discovery_suite, run_real_transfer_benchmark, run_synthetic_benchmark


def test_synthetic_benchmark_verdicts_and_icp():
    res = run_synthetic_benchmark(seed=42, n_per_env=120)
    by_name = {w["world"]: w for w in res["worlds"]}
    assert len(by_name) == 12
    for name, w in by_name.items():
        assert w["audit_verdict"] == w["true_verdict"], f"{name}: {w['audit_verdict']} != {w['true_verdict']}"
    assert by_name["nk_phillips_taylor"]["icp_estimate"] == ["lag_inflation", "output_gap", "supply_cost"]
    assert by_name["euler_consumption"]["icp_estimate"] == ["real_rate", "income_growth"]
    assert by_name["rebase_jump"]["icp_estimate"] == ["x"]
    assert by_name["policy_feedback_reverse"]["icp_estimate"] == ["exog"]
    assert by_name["nonlinear_threshold"]["nonlinear_icp_estimate"] == ["x"]
    assert by_name["unidentifiable_control"]["icp_status"] == "ambiguous"
    assert by_name["weak_instrument_trap"]["icp_status"] == "ambiguous"
    models = {m["model"] for m in res["summary"]}
    assert {"irm_linear", "group_dro", "anchor_cv", "hist_gbm"}.issubset(models)


def test_real_transfer_leaderboard_and_discovery():
    lb = run_real_transfer_benchmark("data")
    assert len(lb["tasks"]) >= 9
    assert len(lb["summary"]) >= 7
    disc = run_real_discovery_suite("data")
    assert len(disc) >= 3
    by_name = {d["name"]: d for d in disc}
    assert by_name["india_headline_cpi"]["best"]["holdout_r2"] > 0.70
