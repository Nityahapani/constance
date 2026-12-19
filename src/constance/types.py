from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class OLSResult:
    names: list[str]
    coef: list[float]
    se: list[float]
    tstat: list[float]
    pvalue: list[float]
    cov_type: str
    n_obs: int
    df_resid: int
    r2: float
    adj_r2: float
    rss: float
    rmse: float
    rank: int
    intercept_included: bool

    def coef_map(self) -> dict[str, float]:
        return dict(zip(self.names, self.coef))

    def to_dict(self) -> dict[str, Any]:
        return {
            "names": self.names,
            "coef": self.coef,
            "se": self.se,
            "tstat": self.tstat,
            "pvalue": self.pvalue,
            "cov_type": self.cov_type,
            "n_obs": self.n_obs,
            "df_resid": self.df_resid,
            "r2": self.r2,
            "adj_r2": self.adj_r2,
            "rss": self.rss,
            "rmse": self.rmse,
        }


@dataclass
class BreakTestResult:
    test: str
    stat: float
    pvalue: float
    break_index: int | None
    break_value: Any
    critical_5pct: float
    n_obs: int
    n_params: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "test": self.test,
            "stat": self.stat,
            "pvalue": self.pvalue,
            "break_index": self.break_index,
            "break_value": str(self.break_value) if self.break_value is not None else None,
            "critical_5pct": self.critical_5pct,
            "n_obs": self.n_obs,
            "n_params": self.n_params,
        }


@dataclass
class ICPResult:
    predictors: list[str]
    estimate: list[str] | None
    accepted_sets: list[list[str]]
    predictor_pvalues: dict[str, float]
    set_pvalues: dict[str, float]
    n_environments: int
    alpha: float
    status: str  # "identified", "ambiguous", "rejected"

    def to_dict(self) -> dict[str, Any]:
        return {
            "predictors": self.predictors,
            "estimate": self.estimate,
            "accepted_sets": self.accepted_sets,
            "predictor_pvalues": self.predictor_pvalues,
            "set_pvalues": self.set_pvalues,
            "n_environments": self.n_environments,
            "alpha": self.alpha,
            "status": self.status,
        }


@dataclass
class AnchorResult:
    names: list[str]
    gamma: float
    intercept: float
    coef: list[float]
    rmse_in: float
    worst_env_rmse: float
    env_rmses: dict[str, float]

    def coef_map(self) -> dict[str, float]:
        return dict(zip(self.names, self.coef))

    def to_dict(self) -> dict[str, Any]:
        return {
            "names": self.names,
            "gamma": self.gamma,
            "intercept": self.intercept,
            "coef": self.coef,
            "rmse_in": self.rmse_in,
            "worst_env_rmse": self.worst_env_rmse,
            "env_rmses": self.env_rmses,
        }


@dataclass
class LawAudit:
    name: str
    target: str
    predictors: list[str]
    env_col: str
    n_obs: int
    n_envs: int
    verdict: str  # "invariant", "conditional", "fragile", "spurious", "unidentified"
    autonomy_score: float
    score_components: dict[str, float]
    pooled: OLSResult
    fixed_effects: OLSResult | None
    icp: ICPResult | None
    anchor_curve: list[dict[str, Any]]
    sign_flip_gamma: float | None
    break_test: BreakTestResult | None
    env_table: list[dict[str, Any]]
    loeo_r2_mean: float
    loeo_r2_min: float
    heterogeneity_q: float
    heterogeneity_p: float
    expected_signs: dict[str, int] = field(default_factory=dict)

    def breakdown_records(self) -> list[dict[str, Any]]:
        return self.env_table

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "target": self.target,
            "predictors": self.predictors,
            "env_col": self.env_col,
            "n_obs": self.n_obs,
            "n_envs": self.n_envs,
            "verdict": self.verdict,
            "autonomy_score": self.autonomy_score,
            "score_components": self.score_components,
            "pooled": self.pooled.to_dict(),
            "fixed_effects": self.fixed_effects.to_dict() if self.fixed_effects else None,
            "icp": self.icp.to_dict() if self.icp else None,
            "anchor_curve": self.anchor_curve,
            "sign_flip_gamma": self.sign_flip_gamma,
            "break_test": self.break_test.to_dict() if self.break_test else None,
            "env_table": self.env_table,
            "loeo_r2_mean": self.loeo_r2_mean,
            "loeo_r2_min": self.loeo_r2_min,
            "heterogeneity_q": self.heterogeneity_q,
            "heterogeneity_p": self.heterogeneity_p,
            "expected_signs": self.expected_signs,
        }


@dataclass
class DiscoveredLaw:
    terms: list[str]
    expression: str
    intercept: float
    coef: dict[str, float]
    complexity: int
    mean_env_rmse: float
    worst_env_rmse: float
    coef_dispersion: float
    objective: float
    holdout_rmse: float | None = None
    holdout_r2: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "terms": self.terms,
            "expression": self.expression,
            "intercept": self.intercept,
            "coef": self.coef,
            "complexity": self.complexity,
            "mean_env_rmse": self.mean_env_rmse,
            "worst_env_rmse": self.worst_env_rmse,
            "coef_dispersion": self.coef_dispersion,
            "objective": self.objective,
            "holdout_rmse": self.holdout_rmse,
            "holdout_r2": self.holdout_r2,
        }
