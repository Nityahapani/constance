from __future__ import annotations

import csv
import io
import json
from typing import Any

import pandas as pd

from constance.invariance import audit_law
from constance.types import LawAudit


def parse_formula(formula: str) -> tuple[str, list[str], str]:
    """Parse 'target ~ x1 + x2 | env_col' into (target, predictors, env_col)."""
    if "~" not in formula or "|" not in formula:
        raise ValueError("Formula must have form 'target ~ x1 + x2 | env_col'")
    lhs, rest = formula.split("~", 1)
    rhs, env = rest.split("|", 1)
    target = lhs.strip()
    env_col = env.strip()
    predictors = [p.strip() for p in rhs.split("+") if p.strip()]
    if not target or not env_col or not predictors:
        raise ValueError(f"Incomplete formula: {formula!r}")
    return target, predictors, env_col


def audit_formula(
    df: pd.DataFrame,
    formula: str,
    time: str | None = None,
    name: str | None = None,
    expected_signs: dict[str, int] | None = None,
    min_env_obs: int = 10,
    icp_demean: bool = False,
) -> LawAudit:
    """Ergonomic one-line invariance audit: audit_formula(df, 'y ~ x1 + x2 | env', time='year')."""
    target, predictors, env_col = parse_formula(formula)
    needed = [target, env_col] + predictors + ([time] if time else [])
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise KeyError(f"Missing columns in dataframe: {missing}")
    return audit_law(
        df,
        target=target,
        predictors=predictors,
        env_col=env_col,
        name=name or formula.strip(),
        time_col=time,
        expected_signs=expected_signs,
        min_env_obs=min_env_obs,
        icp_demean=icp_demean,
    )


def format_records(rows: list[dict[str, Any]], fmt: str = "json") -> str:
    """Render flat dictionaries as json, csv, md, latex, or plain table."""
    mode = fmt.lower()
    if mode == "json":
        return json.dumps(rows, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    if not rows:
        return ""
    cols = list(rows[0].keys())
    if mode == "csv":
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})
        return buf.getvalue().rstrip("\n")
    if mode == "md":
        hdr = "| " + " | ".join(cols) + " |"
        sep = "| " + " | ".join("---" for _ in cols) + " |"
        body = ["| " + " | ".join(str(r.get(c, "")) for c in cols) + " |" for r in rows]
        return "\n".join([hdr, sep] + body)
    if mode == "latex":
        def _esc(v: Any) -> str:
            return str(v).replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")
        spec = "l" * len(cols)
        lines = [
            f"\\begin{{tabular}}{{{spec}}}",
            "\\toprule",
            " & ".join(_esc(c) for c in cols) + " \\\\",
            "\\midrule",
        ]
        for r in rows:
            lines.append(" & ".join(_esc(r.get(c, "")) for c in cols) + " \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        return "\n".join(lines)
    if mode == "table":
        widths = {c: max(len(c), max(len(str(r.get(c, ""))) for r in rows)) for c in cols}
        hdr = "  ".join(c.ljust(widths[c]) for c in cols)
        sep = "  ".join("-" * widths[c] for c in cols)
        body = ["  ".join(str(r.get(c, "")).ljust(widths[c]) for c in cols) for r in rows]
        return "\n".join([hdr, sep] + body)
    raise ValueError(f"Unsupported format: {fmt!r}")
