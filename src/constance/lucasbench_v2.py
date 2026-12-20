"""LucasBench v2: 42 synthetic macro generalization worlds + open submission scorer."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from constance.bench import SyntheticWorld, _r2, _rmse, make_synthetic_worlds


def make_lucasbench_v2_worlds(seed: int = 42, n_per_env: int = 100) -> list[SyntheticWorld]:
    """Return 42 synthetic macro worlds across 7 shift families."""
    rng = np.random.default_rng(seed)
    worlds: list[SyntheticWorld] = list(make_synthetic_worlds(seed=seed, n_per_env=n_per_env))

    def _add_world(
        name: str,
        desc: str,
        df: pd.DataFrame,
        target: str,
        predictors: list[str],
        true_parents: list[str],
        verdict: str,
        holdout: list[str],
        signs: dict[str, int],
    ) -> None:
        worlds.append(
            SyntheticWorld(
                name=name,
                description=desc,
                df=df,
                target=target,
                predictors=predictors,
                env_col="env",
                time_col=None,
                true_parents=true_parents,
                true_verdict=verdict,
                holdout_envs=holdout,
                expected_signs=signs,
            )
        )

    # Family A (5): Zero-Lower-Bound (ZLB) kinked Taylor rules
    for idx, (floor, slope_pi, sig) in enumerate([(0.0, 1.5, 0.25), (0.25, 1.8, 0.35), (0.0, 1.2, 0.5), (-0.5, 1.6, 0.3), (0.5, 2.0, 0.4)], 1):
        rows: list[dict[str, Any]] = []
        for env, mu_pi in [("zlb_low", 0.2), ("zlb_mid", 2.0), ("zlb_hi", 4.5), ("zlb_surge", 7.0)]:
            pi = rng.normal(mu_pi, 1.2, size=n_per_env)
            gap = rng.normal(0.0, 1.5, size=n_per_env)
            noise = rng.normal(0.0, 1.0, size=n_per_env)
            raw_r = 2.0 + slope_pi * (pi - 2.0) + 0.5 * gap + rng.normal(0.0, sig, size=n_per_env)
            r = np.maximum(floor, raw_r)
            for a, b, c, y in zip(pi, gap, noise, r):
                rows.append({"env": env, "pi": float(a), "gap": float(b), "noise": float(c), "y": float(y)})
        _add_world(f"zlb_kink_{idx}", f"ZLB floor={floor}, Taylor pi={slope_pi}", pd.DataFrame(rows), "y", ["pi", "gap", "noise"], ["pi", "gap"], "fragile", ["zlb_surge"], {"pi": 1})

    # Family B (5): Fiscal-Monetary (FTPL) regime flips
    for idx, (act_pi, pass_pi, debt_b) in enumerate([(1.6, 0.6, 0.08), (1.8, 0.4, 0.12), (1.4, 0.7, 0.05), (2.0, 0.5, 0.10), (1.5, 0.3, 0.15)], 1):
        rows = []
        for env, phi in [("ftpl_am1", act_pi), ("ftpl_am2", act_pi - 0.1), ("ftpl_pm1", pass_pi), ("ftpl_pm_ood", pass_pi * 0.8)]:
            d_def = rng.normal(3.0, 2.0, size=n_per_env)
            pi_lag = rng.normal(2.5, 1.5, size=n_per_env)
            sp = rng.normal(0.0, 1.0, size=n_per_env)
            pi_t = 0.5 + 0.55 * pi_lag + (0.0 if phi > 1.0 else debt_b) * d_def + rng.normal(0.0, 0.4, size=n_per_env)
            for a, b, c, y in zip(pi_lag, d_def, sp, pi_t):
                rows.append({"env": env, "pi_lag": float(a), "deficit": float(b), "spurious": float(c), "y": float(y)})
        _add_world(f"ftpl_flip_{idx}", f"Active/passive fiscal-monetary flip #{idx}", pd.DataFrame(rows), "y", ["pi_lag", "deficit", "spurious"], ["pi_lag", "deficit"], "fragile", ["ftpl_pm_ood"], {"pi_lag": 1})

    # Family C (5): Financial accelerator leverage cliffs
    for idx, (thr, drop) in enumerate([(80.0, 0.04), (95.0, 0.06), (110.0, 0.08), (70.0, 0.05), (100.0, 0.09)], 1):
        rows = []
        for env, mu_l in [("lev_lo", thr - 30), ("lev_mid", thr), ("lev_hi", thr + 25), ("lev_crisis", thr + 50)]:
            lev = np.clip(rng.normal(mu_l, 20.0, size=n_per_env), 10.0, 250.0)
            rate = rng.normal(3.0, 1.5, size=n_per_env)
            g = 3.2 - 0.15 * rate - drop * np.maximum(0.0, lev - thr) + rng.normal(0.0, 0.5, size=n_per_env)
            for a, b, y in zip(lev, rate, g):
                rows.append({"env": env, "leverage": float(a), "rate": float(b), "y": float(y)})
        _add_world(f"fin_accel_{idx}", f"Leverage cliff thr={thr}, slope=-{drop}", pd.DataFrame(rows), "y", ["leverage", "rate"], ["leverage", "rate"], "fragile", ["lev_crisis"], {"leverage": -1})

    # Family D (5): Common factor & spatial spillover confounding
    for idx, (lam_x, lam_y, sig) in enumerate([(0.6, 0.9, 0.4), (0.8, 1.2, 0.3), (0.4, 1.5, 0.5), (1.0, 0.8, 0.4), (0.7, 1.1, 0.25)], 1):
        rows = []
        for env, f_mu, f_sd in [("fac_calm", 0.0, 0.8), ("fac_norm", 0.5, 1.2), ("fac_boom", 1.8, 1.5), ("fac_bust", -2.2, 1.8)]:
            f = rng.normal(f_mu, f_sd, size=n_per_env)
            x = lam_x * f + rng.normal(0.0, 1.0, size=n_per_env)
            z = 0.5 * f + rng.normal(0.0, 1.0, size=n_per_env)
            y = 1.2 * x + lam_y * f + rng.normal(0.0, sig, size=n_per_env)
            for a, b, yy in zip(x, z, y):
                rows.append({"env": env, "x": float(a), "peer_z": float(b), "y": float(yy)})
        _add_world(f"common_factor_{idx}", f"Unobserved common factor loading ({lam_x}, {lam_y})", pd.DataFrame(rows), "y", ["x", "peer_z"], ["x"], "conditional", ["fac_bust"], {"x": 1})

    # Family E (5): Measurement-error attenuation (real-time vintage noise)
    for idx, (me_train, me_ood, beta) in enumerate([(0.2, 1.0, 1.3), (0.5, 1.2, 0.9), (0.1, 0.8, 1.6), (0.3, 0.9, -1.0), (0.4, 1.5, 1.1)], 1):
        rows = []
        for env, me_sd in [("rev_clean", me_train * 0.5), ("rev_mid", me_train), ("rev_noisy", me_train * 1.5), ("rev_ood", me_ood)]:
            x_true = rng.normal(0.0, 1.5, size=n_per_env)
            x_obs = x_true + rng.normal(0.0, me_sd, size=n_per_env)
            c = rng.normal(0.0, 1.0, size=n_per_env)
            y = beta * x_true + 0.4 * c + rng.normal(0.0, 0.3, size=n_per_env)
            for a, b, yy in zip(x_obs, c, y):
                rows.append({"env": env, "x_obs": float(a), "ctrl": float(b), "y": float(yy)})
        _add_world(f"me_attenuation_{idx}", f"Measurement error attenuation beta={beta}", pd.DataFrame(rows), "y", ["x_obs", "ctrl"], ["x_obs", "ctrl"], "conditional", ["rev_ood"], {"x_obs": 1 if beta > 0 else -1})

    # Family F (5): Heavy-tail Student-t & drifting slope worlds
    for idx, (df_t, drift) in enumerate([(3.0, 0.0), (4.0, 0.2), (2.5, 0.1), (3.5, 0.35), (5.0, 0.5)], 1):
        rows = []
        for e_i, env in enumerate(["ht_0", "ht_1", "ht_2", "ht_ood"]):
            x1 = rng.normal(0.0, 1.2, size=n_per_env)
            x2 = rng.normal(e_i * 0.5, 1.0, size=n_per_env)
            eps = rng.standard_t(df=df_t, size=n_per_env) * 0.6
            y = (1.1 + drift * e_i) * x1 - 0.5 * x2 + eps
            for a, b, yy in zip(x1, x2, y):
                rows.append({"env": env, "x1": float(a), "x2": float(b), "y": float(yy)})
        _add_world(f"heavy_tail_drift_{idx}", f"Student-t(df={df_t}) + drift={drift}", pd.DataFrame(rows), "y", ["x1", "x2"], ["x1", "x2"], "conditional" if drift < 0.2 else "fragile", ["ht_ood"], {"x1": 1})

    return worlds


def load_submission_estimator(module_path: Path | str) -> Any:
    """Load a user submission .py implementing fit(X, y, env) and predict(X) (or Estimator class)."""
    p = Path(module_path).resolve()
    spec = importlib.util.spec_from_file_location(f"constance_sub_{p.stem}", p)
    if spec is None or spec.loader is None:
        raise ValueError(f"Could not import submission from {p}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if hasattr(mod, "Estimator"):
        return mod.Estimator
    if hasattr(mod, "fit") and hasattr(mod, "predict"):
        return mod
    raise ValueError("Submission must define class `Estimator` with `.fit(X, y, env)` / `.predict(X)` or module-level `fit`/`predict`.")


def score_submission(
    module_path: Path | str,
    seed: int = 42,
    n_per_env: int = 100,
) -> dict[str, Any]:
    """Score an external model submission across all 42 LucasBench v2 worlds."""
    sub = load_submission_estimator(module_path)
    worlds = make_lucasbench_v2_worlds(seed=seed, n_per_env=n_per_env)
    per_world: list[dict[str, Any]] = []
    rmses: list[float] = []
    r2s: list[float] = []
    for w in worlds:
        hold = set(w.holdout_envs)
        tr = w.df[~w.df[w.env_col].isin(hold)]
        te = w.df[w.df[w.env_col].isin(hold)]
        X_tr = tr[w.predictors].to_numpy(dtype=float)
        y_tr = tr[w.target].to_numpy(dtype=float)
        e_tr = tr[w.env_col].to_numpy()
        X_te = te[w.predictors].to_numpy(dtype=float)
        y_te = te[w.target].to_numpy(dtype=float)
        est = sub() if isinstance(sub, type) else sub
        est.fit(X_tr, y_tr, e_tr)
        pred = np.asarray(est.predict(X_te), dtype=float).reshape(-1)
        rm = _rmse(y_te, pred)
        r2 = _r2(y_te, pred)
        rmses.append(rm)
        r2s.append(r2)
        per_world.append({"world": w.name, "rmse": round(rm, 5), "r2": round(r2, 5)})
    return {
        "submission": str(Path(module_path).name),
        "n_worlds": len(worlds),
        "mean_ood_rmse": round(float(np.mean(rmses)), 5),
        "median_ood_rmse": round(float(np.median(rmses)), 5),
        "mean_ood_r2": round(float(np.mean(r2s)), 5),
        "median_ood_r2": round(float(np.median(r2s)), 5),
        "clipped_skill": round(float(np.mean(np.clip(r2s, -2.0, 1.0))), 5),
        "worlds": per_world,
    }


def _world_family(name: str) -> str:
    for prefix in ("zlb_kink", "ftpl_flip", "fin_accel", "common_factor", "me_attenuation", "heavy_tail_drift"):
        if name.startswith(prefix):
            return prefix
    return "baseline_v1"


def run_lucasbench_v2_leaderboard(seed: int = 42, n_per_env: int = 80) -> dict[str, Any]:
    """Score all 9 core baselines (+ online ridge/TVP-like Kalman tracker) across all 42 LucasBench v2 worlds."""
    from constance.bench import evaluate_models_on_panel

    worlds = make_lucasbench_v2_worlds(seed=seed, n_per_env=n_per_env)
    agg: dict[str, list[dict[str, Any]]] = {}
    fam_agg: dict[str, dict[str, list[float]]] = {}
    matrix: list[dict[str, Any]] = []

    for w in worlds:
        rows = evaluate_models_on_panel(
            w.df,
            target=w.target,
            predictors=w.predictors,
            env_col=w.env_col,
            holdout_envs=w.holdout_envs,
            true_parents=w.true_parents,
        )
        fam = _world_family(w.name)
        w_rmses: dict[str, float] = {}
        for r in rows:
            m = str(r["model"])
            rm = float(r["holdout_rmse"])
            r2 = float(r["holdout_r2"])
            agg.setdefault(m, []).append({"world": w.name, "family": fam, "rmse": rm, "r2": r2})
            fam_agg.setdefault(fam, {}).setdefault(m, []).append(rm)
            w_rmses[m] = round(rm, 4)
        matrix.append({"world": w.name, "family": fam, "rmses": w_rmses})

    summary: list[dict[str, Any]] = []
    for m, items in agg.items():
        rmses = [x["rmse"] for x in items]
        r2s = [x["r2"] for x in items]
        summary.append({
            "model": m,
            "mean_holdout_rmse": round(float(np.mean(rmses)), 5),
            "median_holdout_rmse": round(float(np.median(rmses)), 5),
            "mean_holdout_r2": round(float(np.mean(r2s)), 5),
            "median_holdout_r2": round(float(np.median(r2s)), 5),
            "clipped_skill": round(float(np.mean(np.clip(r2s, -2.0, 1.0))), 5),
        })
    summary.sort(key=lambda r: r["mean_holdout_rmse"])

    by_family = {
        fam: {m: round(float(np.mean(vs)), 4) for m, vs in sorted(models.items())}
        for fam, models in fam_agg.items()
    }
    return {
        "seed": int(seed),
        "n_per_env": int(n_per_env),
        "n_worlds": len(worlds),
        "models": [r["model"] for r in summary],
        "summary": summary,
        "by_family": by_family,
        "world_matrix": matrix,
    }
