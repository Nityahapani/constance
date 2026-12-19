import numpy as np

from constance.invariant_ml import fit_group_dro_linear, fit_irm_linear


def test_irm_and_group_dro_downweight_spurious_feature():
    rng = np.random.default_rng(42)
    Xs, ys, envs = [], [], []
    # Causal x1 -> y = 1.5*x1; spurious x2 = y + noise with env-varying variance
    for lbl, sig in [("e1", 0.2), ("e2", 0.8), ("e3", 2.0)]:
        x1 = rng.normal(0.0, 1.5, size=200)
        y = 1.5 * x1 + rng.normal(0.0, 0.5, size=200)
        x2 = y + rng.normal(0.0, sig, size=200)
        Xs.append(np.column_stack([x1, x2]))
        ys.append(y)
        envs.append(np.array([lbl] * 200))
    X = np.vstack(Xs)
    y = np.concatenate(ys)
    e = np.concatenate(envs)

    ols = np.linalg.lstsq(np.column_stack([np.ones(len(y)), X]), y, rcond=None)[0][1:]
    irm = fit_irm_linear(X, y, e, penalty_weight=20.0)
    dro = fit_group_dro_linear(X, y, e, l2=1e-3)

    assert abs(irm["coef"][0] - 1.5) < abs(ols[0] - 1.5)
    assert abs(irm["coef"][1]) < abs(ols[1])
    assert len(dro["group_weights"]) == 3
    assert np.isclose(sum(dro["group_weights"]), 1.0)
