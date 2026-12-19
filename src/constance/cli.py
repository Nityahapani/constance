from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from constance.atlas import write_atlas
from constance.autolaw import discover_laws
from constance.bench import run_synthetic_benchmark
from constance.data import DATA_DIR, fetch_india_states, fetch_world_panel, load_india_states, load_world_panel
from constance.invariance import audit_law
from constance.laws import LawSpec, load_law_dir


def _apply_filters(df: pd.DataFrame, filters: dict[str, Any]) -> pd.DataFrame:
    out = df
    for key, val in filters.items():
        if key.endswith("_min"):
            col = key[:-4]
            if col in out.columns:
                out = out[out[col] >= float(val)]
        elif key.endswith("_max"):
            col = key[:-4]
            if col in out.columns:
                out = out[out[col] <= float(val)]
        elif key in out.columns:
            out = out[out[key] == val]
    return out


def _load_dataset(name: str, data_dir: Path) -> pd.DataFrame:
    if name == "world_panel":
        return load_world_panel(data_dir / "world_panel.csv")
    if name == "india_states":
        return load_india_states(data_dir / "india_states.csv")
    raise ValueError(f"Unknown dataset: {name!r}")


def _audit_spec(spec: LawSpec, data_dir: Path) -> dict[str, Any]:
    df = _apply_filters(_load_dataset(spec.dataset, data_dir), spec.filters)
    res = audit_law(
        df,
        target=spec.target,
        predictors=spec.predictors,
        env_col=spec.env_col,
        name=spec.id,
        time_col=spec.time_col,
        expected_signs=spec.expected_signs,
        min_env_obs=spec.min_env_obs,
    )
    out = res.to_dict()
    out["title"] = spec.title
    out["dataset"] = spec.dataset
    return out


def _cmd_fetch(args: argparse.Namespace) -> int:
    out_dir = Path(args.data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.dataset in ("all", "world"):
        df_w = fetch_world_panel(out_dir / "world_panel.csv", start_year=args.start_year, end_year=args.end_year)
        print(f"world_panel: {len(df_w)} rows, {df_w['iso3'].nunique()} countries -> {out_dir / 'world_panel.csv'}")
    if args.dataset in ("all", "india"):
        df_i = fetch_india_states(out_dir / "india_states.csv", start_fy=args.india_start_fy, end_fy=args.india_end_fy)
        print(f"india_states: {len(df_i)} rows, {df_i['state'].nunique()} states -> {out_dir / 'india_states.csv'}")
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    df = pd.read_csv(args.csv)
    predictors = [p.strip() for p in args.predictors.split(",") if p.strip()]
    res = audit_law(
        df,
        target=args.target,
        predictors=predictors,
        env_col=args.env_col,
        name=args.name,
        time_col=args.time_col,
    )
    payload = res.to_dict()
    if args.out:
        Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    else:
        print(json.dumps(payload, indent=2))
    return 0


def _cmd_discover(args: argparse.Namespace) -> int:
    df = pd.read_csv(args.csv)
    predictors = [p.strip() for p in args.predictors.split(",") if p.strip()]
    holdout = [h.strip() for h in args.holdout.split(",") if h.strip()] if args.holdout else None
    res = discover_laws(
        df,
        target=args.target,
        predictors=predictors,
        env_col=args.env_col,
        holdout_envs=holdout,
        max_terms=args.max_terms,
        include_interactions=args.interactions,
        include_ratios=args.ratios,
        include_logs=args.logs,
    )
    out = {
        "best": res["best"].to_dict(),
        "pareto": [x.to_dict() for x in res["pareto"]],
        "sympy_template": res["sympy_template"],
    }
    print(json.dumps(out, indent=2))
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    res = run_synthetic_benchmark(seed=args.seed, n_per_env=args.n_per_env)
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    else:
        print(json.dumps(res, indent=2))
    return 0


def _cmd_atlas(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    specs = load_law_dir(args.laws_dir)
    audits = [_audit_spec(spec, data_dir) for spec in specs]
    bench = run_synthetic_benchmark(seed=args.seed, n_per_env=args.n_per_env) if args.include_bench else None
    dest = write_atlas(args.out, audits, bench=bench)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps({"audits": audits, "bench": bench}, indent=2), encoding="utf-8")
    print(f"wrote atlas: {dest} ({len(audits)} laws)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="constance", description="Invariance testing for macroeconomic panels.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_fetch = sub.add_parser("fetch", help="Download public macro panels (World Bank, MoSPI, Open-Meteo).")
    p_fetch.add_argument("--dataset", choices=["all", "world", "india"], default="all")
    p_fetch.add_argument("--data-dir", default=str(DATA_DIR))
    p_fetch.add_argument("--start-year", type=int, default=1970)
    p_fetch.add_argument("--end-year", type=int, default=2025)
    p_fetch.add_argument("--india-start-fy", type=int, default=2011)
    p_fetch.add_argument("--india-end-fy", type=int, default=2024)
    p_fetch.set_defaults(func=_cmd_fetch)

    p_audit = sub.add_parser("audit", help="Run an invariance audit on a CSV panel.")
    p_audit.add_argument("--csv", required=True)
    p_audit.add_argument("--target", required=True)
    p_audit.add_argument("--predictors", required=True, help="Comma-separated column names.")
    p_audit.add_argument("--env-col", required=True)
    p_audit.add_argument("--time-col", default=None)
    p_audit.add_argument("--name", default=None)
    p_audit.add_argument("--out", default=None)
    p_audit.set_defaults(func=_cmd_audit)

    p_disc = sub.add_parser("discover", help="Search sparse invariant equations on a CSV panel.")
    p_disc.add_argument("--csv", required=True)
    p_disc.add_argument("--target", required=True)
    p_disc.add_argument("--predictors", required=True)
    p_disc.add_argument("--env-col", required=True)
    p_disc.add_argument("--holdout", default=None)
    p_disc.add_argument("--max-terms", type=int, default=3)
    p_disc.add_argument("--interactions", action="store_true")
    p_disc.add_argument("--ratios", action="store_true")
    p_disc.add_argument("--logs", action="store_true")
    p_disc.set_defaults(func=_cmd_discover)

    p_bench = sub.add_parser("bench", help="Run synthetic LucasBench suite.")
    p_bench.add_argument("--seed", type=int, default=42)
    p_bench.add_argument("--n-per-env", type=int, default=120)
    p_bench.add_argument("--out", default=None)
    p_bench.set_defaults(func=_cmd_bench)

    p_atlas = sub.add_parser("atlas", help="Build static HTML atlas from laws/ and data/.")
    p_atlas.add_argument("--laws-dir", default="laws")
    p_atlas.add_argument("--data-dir", default=str(DATA_DIR))
    p_atlas.add_argument("--out", default="docs/index.html")
    p_atlas.add_argument("--json-out", default=None)
    p_atlas.add_argument("--include-bench", action="store_true")
    p_atlas.add_argument("--seed", type=int, default=42)
    p_atlas.add_argument("--n-per-env", type=int, default=120)
    p_atlas.set_defaults(func=_cmd_atlas)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
