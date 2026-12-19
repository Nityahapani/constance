from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any


def _svg_bar(score: float, verdict: str = "") -> str:
    pct = max(0.0, min(1.0, score)) * 100.0
    if verdict == "unidentified":
        color = "#8b8b82"
    elif score >= 0.72:
        color = "#1f6f54"
    elif score >= 0.45:
        color = "#9a6700"
    else:
        color = "#a4262c"
    return (
        f'<svg width="110" height="10" viewBox="0 0 110 10" aria-hidden="true">'
        f'<rect x="0" y="1" width="110" height="8" rx="2" fill="#e6e6e2"/>'
        f'<rect x="0" y="1" width="{pct * 1.1:.1f}" height="8" rx="2" fill="{color}"/>'
        f"</svg>"
    )


def _svg_forest(env_table: list[dict[str, Any]], predictor: str, pooled_coef: float) -> str:
    key_c = f"coef_{predictor}"
    key_s = f"se_{predictor}"
    pts = [r for r in env_table if key_c in r and key_s in r]
    if not pts:
        return ""
    lo = min(min(r[key_c] - 1.96 * r[key_s] for r in pts), pooled_coef, 0.0)
    hi = max(max(r[key_c] + 1.96 * r[key_s] for r in pts), pooled_coef, 0.0)
    span = hi - lo if hi > lo else 1.0
    pad = span * 0.12
    lo -= pad
    hi += pad

    w, row_h, left_w, right_w = 560, 24, 185, 345
    h = 28 + row_h * len(pts)

    def x_px(val: float) -> float:
        return left_w + (val - lo) / (hi - lo) * right_w

    lines = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img">']
    zx = x_px(0.0)
    px = x_px(pooled_coef)
    lines.append(f'<line x1="{zx:.1f}" y1="6" x2="{zx:.1f}" y2="{h - 18}" stroke="#c2c2bc" stroke-dasharray="3,3"/>')
    lines.append(f'<line x1="{px:.1f}" y1="6" x2="{px:.1f}" y2="{h - 18}" stroke="#1f6f54" stroke-opacity="0.55" stroke-width="1.5"/>')

    for i, r in enumerate(pts):
        y = 18 + i * row_h
        c = r[key_c]
        se = r[key_s]
        x1 = x_px(c - 1.96 * se)
        x2 = x_px(c + 1.96 * se)
        xc = x_px(c)
        lbl = html.escape(str(r["env"])[:26])
        lines.append(f'<text x="{left_w - 8}" y="{y + 4}" text-anchor="end" font-size="11" fill="#33332f">{lbl}</text>')
        lines.append(f'<line x1="{x1:.1f}" y1="{y}" x2="{x2:.1f}" y2="{y}" stroke="#44443f" stroke-width="1.5"/>')
        lines.append(f'<circle cx="{xc:.1f}" cy="{y}" r="3.5" fill="#1a1a18"/>')

    lines.append(f'<text x="{left_w}" y="{h - 4}" font-size="10" fill="#666">{lo:.3g}</text>')
    lines.append(f'<text x="{zx:.1f}" y="{h - 4}" text-anchor="middle" font-size="10" fill="#666">0</text>')
    lines.append(f'<text x="{left_w + right_w}" y="{h - 4}" text-anchor="end" font-size="10" fill="#666">{hi:.3g}</text>')
    lines.append("</svg>")
    return "".join(lines)


def _svg_phase(phase: dict[str, Any]) -> str:
    cells = phase.get("cells", [])
    if not cells:
        return ""
    colors = {
        "holds": "#1f6f54",
        "shifted": "#9a6700",
        "weak": "#8b8b82",
        "flipped": "#a4262c",
    }
    w = 560
    cell_w = w / len(cells)
    parts = [f'<svg width="{w}" height="64" viewBox="0 0 {w} 64" role="img">']
    for i, c in enumerate(cells):
        x = i * cell_w
        fill = colors.get(c["status"], "#8b8b82")
        lbl = html.escape(str(c["bin"])[:16])
        parts.append(f'<rect x="{x + 2:.1f}" y="4" width="{cell_w - 4:.1f}" height="28" rx="3" fill="{fill}" fill-opacity="0.16" stroke="{fill}" stroke-width="1"/>')
        parts.append(f'<text x="{x + cell_w / 2:.1f}" y="22" text-anchor="middle" font-size="11" font-family="ui-monospace, monospace" fill="#1a1a18">{c["coef"]:+.3f}</text>')
        parts.append(f'<text x="{x + cell_w / 2:.1f}" y="46" text-anchor="middle" font-size="10" fill="#5c5c55">{lbl}</text>')
        parts.append(f'<text x="{x + cell_w / 2:.1f}" y="58" text-anchor="middle" font-size="9" fill="{fill}">{html.escape(c["status"])}</text>')
    parts.append("</svg>")
    return "".join(parts)


def render_atlas_html(
    audits: list[dict[str, Any]],
    bench: dict[str, Any] | None = None,
    title: str = "constance — empirical invariance atlas",
) -> str:
    rows_html = []
    details_html = []
    cf_rows_html = []

    for a in audits:
        verdict = html.escape(a["verdict"])
        dataset = html.escape(str(a.get("dataset", "")))
        score = float(a["autonomy_score"])
        loeo = float(a["loeo_r2_mean"])
        het_p = float(a["heterogeneity_p"])
        icp_st = a["icp"]["status"] if a.get("icp") else "n/a"
        brk_p = f"{a['break_test']['pvalue']:.3f}" if a.get("break_test") else "n/a"
        rows_html.append(
            f"<tr>"
            f'<td><a href="#law-{html.escape(a["name"])}">{html.escape(a["name"])}</a></td>'
            f'<td class="small mono">{dataset}</td>'
            f'<td><span class="tag tag-{verdict}">{verdict}</span></td>'
            f'<td>{_svg_bar(score, verdict)} <span class="num">{score:.2f}</span></td>'
            f'<td class="num">{a["n_obs"]}</td>'
            f'<td class="num">{a["n_envs"]}</td>'
            f'<td class="num">{loeo:.3f}</td>'
            f'<td class="num">{het_p:.4f}</td>'
            f'<td class="num">{brk_p}</td>'
            f"<td>{html.escape(icp_st)}</td>"
            f"</tr>"
        )

        cf = a.get("counterfactual")
        if cf:
            shock_str = ", ".join(f"{k}{v:+g}" for k, v in cf["shocks"].items())
            iv = cf["anchor"]["shocked_interval"]
            flag = "yes" if cf["sign_disagreement"] else "no"
            cf_rows_html.append(
                f"<tr>"
                f'<td>{html.escape(a["name"])}</td>'
                f'<td class="mono small">{html.escape(shock_str)}</td>'
                f'<td class="num">{cf["pooled_ols"]["delta"]:+.3f}</td>'
                f'<td class="num">{cf["anchor"]["delta"]:+.3f}</td>'
                f'<td class="num">[{iv[0]:.2f}, {iv[1]:.2f}]</td>'
                f"<td>{flag}</td>"
                f"</tr>"
            )

        primary_pred = a["predictors"][0]
        p_idx = a["pooled"]["names"].index(primary_pred)
        pooled_c = float(a["pooled"]["coef"][p_idx])
        forest = _svg_forest(a.get("env_table", []), primary_pred, pooled_c)

        phase_html = ""
        if a.get("phase"):
            ph = a["phase"]
            phase_html = (
                f'<p class="small">Slope by <code>{html.escape(ph["regime_col"])}</code> bin for <code>{html.escape(ph["predictor"])}</code></p>'
                f'<div class="svg-wrap">{_svg_phase(ph)}</div>'
            )

        env_rows = []
        for r in a.get("env_table", []):
            env_rows.append(
                f"<tr><td>{html.escape(str(r['env']))}</td>"
                f"<td class=\"num\">{r['n_obs']}</td>"
                f"<td class=\"num\">{r.get(f'coef_{primary_pred}', '')}</td>"
                f"<td class=\"num\">{r.get(f'se_{primary_pred}', '')}</td>"
                f"<td class=\"num\">{r['r2']}</td>"
                f"<td class=\"num\">{r['loeo_r2']}</td></tr>"
            )

        details_html.append(
            f'<section class="card" id="law-{html.escape(a["name"])}">'
            f'<div class="card-head"><h3>{html.escape(a["name"])}</h3>'
            f'<span class="tag tag-{verdict}">{verdict} ({score:.2f})</span></div>'
            f'<p class="mono small">{dataset} &nbsp;|&nbsp; {html.escape(a["target"])} ~ {html.escape(" + ".join(a["predictors"]))} &nbsp;|&nbsp; env: {html.escape(a["env_col"])}</p>'
            f'<p class="small">Slope by environment for <code>{html.escape(primary_pred)}</code> (green line: pooled {pooled_c:.4f})</p>'
            f'<div class="svg-wrap">{forest}</div>'
            f"{phase_html}"
            f'<table><thead><tr><th>env</th><th>n</th><th>coef</th><th>se</th><th>r2</th><th>loeo r2</th></tr></thead>'
            f"<tbody>{''.join(env_rows)}</tbody></table>"
            f"</section>"
        )

    cf_section_html = ""
    if cf_rows_html:
        cf_section_html = (
            '<h2>Counterfactual shock comparison (gamma=5, 90% conformal)</h2>'
            '<table><thead><tr><th>law</th><th>shock</th><th>ols delta</th><th>anchor delta</th><th>anchor 90% interval</th><th>sign flip</th></tr></thead>'
            f"<tbody>{''.join(cf_rows_html)}</tbody></table>"
        )

    bench_html = ""
    if bench:
        b_rows = []
        for item in bench.get("summary", []):
            f1 = f"{item['mean_parent_f1']:.3f}" if item.get("mean_parent_f1") is not None else "n/a"
            b_rows.append(
                f"<tr><td>{html.escape(item['model'])}</td>"
                f"<td class=\"num\">{item['mean_holdout_rmse']:.4f}</td>"
                f"<td class=\"num\">{item['mean_holdout_r2']:.4f}</td>"
                f"<td class=\"num\">{f1}</td></tr>"
            )
        w_rows = []
        for w in bench.get("worlds", []):
            w_rows.append(
                f"<tr><td>{html.escape(w['world'])}</td>"
                f"<td>{html.escape(w['true_verdict'])}</td>"
                f"<td>{html.escape(w['audit_verdict'])}</td>"
                f"<td class=\"num\">{w['autonomy_score']:.2f}</td>"
                f"<td>{html.escape(str(w['icp_status']))}</td>"
                f"<td>{html.escape(str(w['icp_estimate']))}</td></tr>"
            )
        bench_html = (
            '<h2>Synthetic benchmark</h2>'
            '<table><thead><tr><th>model</th><th>mean ood rmse</th><th>mean ood r2</th><th>mean parent f1</th></tr></thead>'
            f"<tbody>{''.join(b_rows)}</tbody></table>"
            '<h3>Per-world audit</h3>'
            '<table><thead><tr><th>world</th><th>expected</th><th>audit</th><th>score</th><th>icp status</th><th>icp set</th></tr></thead>'
            f"<tbody>{''.join(w_rows)}</tbody></table>"
        )

    payload_json = json.dumps({"audits": audits, "bench": bench}).replace("</", "<\\/")

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{html.escape(title)}</title>
<style>
  :root {{
    --bg: #fafaf7;
    --panel: #ffffff;
    --ink: #1a1a18;
    --muted: #5c5c55;
    --border: #dfdfd8;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--bg);
    color: var(--ink);
    font: 14px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }}
  main {{ max-width: 980px; margin: 0 auto; padding: 36px 20px 60px; }}
  h1 {{ font-size: 24px; margin: 0 0 6px; letter-spacing: -0.02em; }}
  h2 {{ font-size: 17px; margin: 32px 0 10px; border-bottom: 1px solid var(--border); padding-bottom: 6px; }}
  h3 {{ font-size: 15px; margin: 0; }}
  p {{ margin: 6px 0 12px; color: var(--muted); }}
  a {{ color: #1f4f78; text-decoration: none; }}
  a:hover {{ text-decoration: underline; }}
  table {{ width: 100%; border-collapse: collapse; background: var(--panel); border: 1px solid var(--border); margin: 10px 0 16px; }}
  th, td {{ padding: 7px 10px; border-bottom: 1px solid var(--border); text-align: left; font-size: 13px; }}
  th {{ font-weight: 600; background: #f2f2ec; }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .small {{ font-size: 12px; }}
  .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 6px; padding: 16px; margin: 14px 0; }}
  .card-head {{ display: flex; justify-content: space-between; align-items: center; gap: 12px; }}
  .svg-wrap {{ overflow-x: auto; margin: 8px 0 10px; }}
  .tag {{ display: inline-block; padding: 2px 7px; border-radius: 3px; font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.03em; }}
  .tag-invariant {{ background: #e3f2ec; color: #1b5e46; }}
  .tag-conditional {{ background: #f6ecd4; color: #7a5200; }}
  .tag-fragile {{ background: #f9e4e2; color: #8c2020; }}
  .tag-spurious {{ background: #f1d8da; color: #73111a; }}
  .tag-unidentified {{ background: #e9e9e5; color: #474742; }}
  code {{ background: #efefea; padding: 1px 4px; border-radius: 3px; font-size: 12px; }}
</style>
</head>
<body>
<main>
  <h1>constance</h1>
  <p>Cross-environment invariance audits for macroeconomic relationships. Data from World Bank, US BEA, Eurostat, MoSPI eSankhyiki, and NASA POWER.</p>
  <h2>Law summary</h2>
  <table>
    <thead>
      <tr>
        <th>law</th><th>dataset</th><th>verdict</th><th>score</th><th>n</th><th>envs</th>
        <th>loeo r2</th><th>het p</th><th>break p</th><th>icp</th>
      </tr>
    </thead>
    <tbody>{''.join(rows_html)}</tbody>
  </table>
  {cf_section_html}
  {bench_html}
  <h2>Breakdown by environment</h2>
  {''.join(details_html)}
</main>
<script>window.__CONSTANCE_DATA__ = {payload_json};</script>
</body>
</html>
"""


def write_atlas(
    out_path: Path | str,
    audits: list[dict[str, Any]],
    bench: dict[str, Any] | None = None,
) -> Path:
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(render_atlas_html(audits, bench=bench), encoding="utf-8")
    return dest
