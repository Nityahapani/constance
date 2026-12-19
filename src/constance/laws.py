from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class LawSpec(BaseModel):
    id: str
    title: str
    dataset: str  # "world_panel" or "india_states"
    target: str
    predictors: list[str]
    env_col: str
    time_col: str | None = None
    expected_signs: dict[str, int] = Field(default_factory=dict)
    min_env_obs: int = 10
    icp_demean: bool = False
    phase_col: str | None = None
    phase_bins: int = 5
    shock: dict[str, float] = Field(default_factory=dict)
    filters: dict[str, Any] = Field(default_factory=dict)
    notes: str = ""


def load_law_spec(path: Path | str) -> LawSpec:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return LawSpec.model_validate(raw)


def load_law_dir(directory: Path | str) -> list[LawSpec]:
    base = Path(directory)
    specs = [load_law_spec(p) for p in sorted(base.glob("*.yaml"))]
    return specs


def validate_law_dir(directory: Path | str, data_dir: Path | str | None = None) -> list[str]:
    errors: list[str] = []
    base = Path(directory)
    files = sorted(base.glob("*.yaml"))
    if not files:
        return [f"No YAML specs found in {base}"]

    seen_ids: set[str] = set()
    datasets: dict[str, set[str]] = {}
    if data_dir is not None:
        dd = Path(data_dir)
        for name in (
            "world_panel",
            "india_states",
            "us_counties",
            "eu_nuts3",
            "india_rebase_gva",
            "bis_policy_rates",
            "india_monthly",
            "bis_credit_gap",
            "bis_long_cpi",
            "bis_eer_panel",
            "owid_co2_panel",
            "us_county_income",
            "bis_dsr",
            "eu_hicp",
            "rtdsm_vintages",
        ):
            p = dd / f"{name}.csv"
            if p.exists():
                import pandas as pd
                datasets[name] = set(pd.read_csv(p, nrows=1).columns)

    for path in files:
        try:
            spec = load_law_spec(path)
        except Exception as exc:
            errors.append(f"{path.name}: {exc}")
            continue
        if spec.id in seen_ids:
            errors.append(f"{path.name}: duplicate id {spec.id!r}")
        seen_ids.add(spec.id)
        if not spec.predictors:
            errors.append(f"{path.name}: empty predictors list")
        if spec.dataset in datasets:
            cols = datasets[spec.dataset]
            needed = [spec.target, spec.env_col] + spec.predictors
            if spec.time_col:
                needed.append(spec.time_col)
            if spec.phase_col:
                needed.append(spec.phase_col)
            missing = [c for c in needed if c not in cols]
            if missing:
                errors.append(f"{path.name}: missing columns in {spec.dataset}: {missing}")
    return errors
