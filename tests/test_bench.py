from constance.bench import run_synthetic_benchmark


def test_synthetic_benchmark_verdicts_and_icp():
    res = run_synthetic_benchmark(seed=42, n_per_env=120)
    by_name = {w["world"]: w for w in res["worlds"]}
    assert len(by_name) == 6
    for name, w in by_name.items():
        assert w["audit_verdict"] == w["true_verdict"], f"{name}: {w['audit_verdict']} != {w['true_verdict']}"
    assert by_name["nk_phillips_taylor"]["icp_estimate"] == ["lag_inflation", "output_gap", "supply_cost"]
    assert by_name["euler_consumption"]["icp_estimate"] == ["real_rate", "income_growth"]
    assert by_name["rebase_jump"]["icp_estimate"] == ["x"]
    assert by_name["unidentifiable_control"]["icp_status"] == "ambiguous"
