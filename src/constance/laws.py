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
