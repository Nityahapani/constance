from constance.case_studies import run_case_studies


def test_run_case_studies_outputs():
    res = run_case_studies("data")
    assert res["it_did_event_study"]["n_entities"] >= 100
    assert res["it_did_callaway_santanna"]["overall_att"] is not None
    assert res["synth_india_fit"]["n_donors"] >= 30
    assert res["granger_india_monthly"]["n_edges"] >= 1
    assert res["pc_global_skeleton"]["n_envs"] >= 2
    assert len(res["cointegration"]) >= 5
