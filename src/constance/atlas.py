from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any


def _fmt_break(val: Any) -> str:
    if val is None:
        return "n/a"
    try:
        f = float(val)
        if abs(f - round(f)) < 1e-6:
            return str(int(round(f)))
        return f"{f:.2f}"
    except Exception:
        return str(val)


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
        f'<svg width="96" height="10" viewBox="0 0 96 10" aria-hidden="true">'
        f'<rect x="0" y="1" width="96" height="8" rx="2" fill="#e6e6e2"/>'
        f'<rect x="0" y="1" width="{pct * 0.96:.1f}" height="8" rx="2" fill="{color}"/>'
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

    w, row_h, left_w, right_w = 540, 22, 175, 335
    h = 26 + row_h * len(pts)

    def x_px(val: float) -> float:
        return left_w + (val - lo) / (hi - lo) * right_w

    lines = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img">']
    zx = x_px(0.0)
    px = x_px(pooled_coef)
    lines.append(f'<line x1="{zx:.1f}" y1="6" x2="{zx:.1f}" y2="{h - 16}" stroke="#c2c2bc" stroke-dasharray="3,3"/>')
    lines.append(f'<line x1="{px:.1f}" y1="6" x2="{px:.1f}" y2="{h - 16}" stroke="#1f6f54" stroke-opacity="0.55" stroke-width="1.5"/>')

    for i, r in enumerate(pts):
        y = 16 + i * row_h
        c = r[key_c]
        se = r[key_s]
        x1 = x_px(c - 1.96 * se)
        x2 = x_px(c + 1.96 * se)
        xc = x_px(c)
        lbl = html.escape(str(r["env"])[:24])
        lines.append(f'<text x="{left_w - 8}" y="{y + 4}" text-anchor="end" font-size="11" fill="#33332f">{lbl}</text>')
        lines.append(f'<line x1="{x1:.1f}" y1="{y}" x2="{x2:.1f}" y2="{y}" stroke="#44443f" stroke-width="1.5"/>')
        lines.append(f'<circle cx="{xc:.1f}" cy="{y}" r="3.2" fill="#1a1a18"/>')

    lines.append(f'<text x="{left_w}" y="{h - 3}" font-size="10" fill="#666">{lo:.3g}</text>')
    lines.append(f'<text x="{zx:.1f}" y="{h - 3}" text-anchor="middle" font-size="10" fill="#666">0</text>')
    lines.append(f'<text x="{left_w + right_w}" y="{h - 3}" text-anchor="end" font-size="10" fill="#666">{hi:.3g}</text>')
    lines.append("</svg>")
    return "".join(lines)


def _svg_anchor_curve(anchor_curve: list[dict[str, Any]], predictor: str) -> str:
    if len(anchor_curve) < 2:
        return ""
    vals = [pt["coef"].get(predictor) for pt in anchor_curve if predictor in pt["coef"]]
    if len(vals) < 2:
        return ""
    ys = [float(v) for v in vals]
    lo = min(min(ys), 0.0)
    hi = max(max(ys), 0.0)
    span = hi - lo if hi > lo else 1.0
    lo -= span * 0.14
    hi += span * 0.14

    w, h, pad_l, pad_r, pad_t, pad_b = 540, 120, 48, 20, 12, 24
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    def x_px(i: int) -> float:
        return pad_l + (i / (len(anchor_curve) - 1)) * pw

    def y_px(v: float) -> float:
        return pad_t + (1.0 - (v - lo) / (hi - lo)) * ph

    zy = y_px(0.0)
    pts_str = " ".join(f"{x_px(i):.1f},{y_px(v):.1f}" for i, v in enumerate(ys))
    parts = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img">']
    parts.append(f'<line x1="{pad_l}" y1="{zy:.1f}" x2="{w - pad_r}" y2="{zy:.1f}" stroke="#c2c2bc" stroke-dasharray="3,3"/>')
    parts.append(f'<polyline fill="none" stroke="#1f4f78" stroke-width="2" points="{pts_str}"/>')
    for i, (pt, v) in enumerate(zip(anchor_curve, ys)):
        cx, cy = x_px(i), y_px(v)
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3" fill="#1f4f78"/>')
        parts.append(f'<text x="{cx:.1f}" y="{h - 6}" text-anchor="middle" font-size="9" fill="#666">{pt["gamma"]:g}</text>')
    parts.append(f'<text x="{pad_l - 6}" y="{pad_t + 8}" text-anchor="end" font-size="9" fill="#666">{hi:.3g}</text>')
    parts.append(f'<text x="{pad_l - 6}" y="{pad_t + ph}" text-anchor="end" font-size="9" fill="#666">{lo:.3g}</text>')
    parts.append(f'<text x="{pad_l + pw / 2:.1f}" y="{h - 1}" text-anchor="middle" font-size="9" fill="#888">gamma (0 = FE, 1 = OLS, large = IV)</text>')
    parts.append("</svg>")
    return "".join(parts)


def _svg_rolling(rolling: list[dict[str, Any]]) -> str:
    if len(rolling) < 2:
        return ""
    ys = [float(r["coef"]) for r in rolling]
    lo = min(min(r["coef"] - 1.96 * r["se"] for r in rolling), 0.0)
    hi = max(max(r["coef"] + 1.96 * r["se"] for r in rolling), 0.0)
    span = hi - lo if hi > lo else 1.0
    lo -= span * 0.1
    hi += span * 0.1

    w, h, pad_l, pad_r, pad_t, pad_b = 540, 120, 48, 20, 12, 22
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    def x_px(i: int) -> float:
        return pad_l + (i / (len(rolling) - 1)) * pw

    def y_px(v: float) -> float:
        return pad_t + (1.0 - (v - lo) / (hi - lo)) * ph

    zy = y_px(0.0)
    top_band = [f"{x_px(i):.1f},{y_px(r['coef'] + 1.96 * r['se']):.1f}" for i, r in enumerate(rolling)]
    bot_band = [f"{x_px(i):.1f},{y_px(r['coef'] - 1.96 * r['se']):.1f}" for i in range(len(rolling) - 1, -1, -1) for r in [rolling[i]]]
    line_pts = " ".join(f"{x_px(i):.1f},{y_px(v):.1f}" for i, v in enumerate(ys))

    parts = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img">']
    parts.append(f'<polygon points="{" ".join(top_band + bot_band)}" fill="#1f6f54" fill-opacity="0.14"/>')
    parts.append(f'<line x1="{pad_l}" y1="{zy:.1f}" x2="{w - pad_r}" y2="{zy:.1f}" stroke="#c2c2bc" stroke-dasharray="3,3"/>')
    parts.append(f'<polyline fill="none" stroke="#1f6f54" stroke-width="2" points="{line_pts}"/>')
    parts.append(f'<text x="{pad_l}" y="{h - 5}" font-size="9" fill="#666">{_fmt_break(rolling[0]["mid"])}</text>')
    parts.append(f'<text x="{w - pad_r}" y="{h - 5}" text-anchor="end" font-size="9" fill="#666">{_fmt_break(rolling[-1]["mid"])}</text>')
    parts.append(f'<text x="{pad_l - 6}" y="{pad_t + 8}" text-anchor="end" font-size="9" fill="#666">{hi:.3g}</text>')
    parts.append(f'<text x="{pad_l - 6}" y="{pad_t + ph}" text-anchor="end" font-size="9" fill="#666">{lo:.3g}</text>')
    parts.append("</svg>")
    return "".join(parts)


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
    w = 540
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
    leaderboard: dict[str, Any] | None = None,
    discoveries: list[dict[str, Any]] | None = None,
    title: str = "constance — empirical invariance atlas",
) -> str:
    rows_html = []
    details_html = []
    cf_rows_html = []
    datasets = sorted({str(a.get("dataset", "")) for a in audits})
    verdicts = sorted({str(a["verdict"]) for a in audits})

    for a in audits:
        verdict = html.escape(a["verdict"])
        dataset = html.escape(str(a.get("dataset", "")))
        score = float(a["autonomy_score"])
        loeo = float(a["loeo_r2_mean"])
        het_p = float(a["heterogeneity_p"])
        icp_st = a["icp"]["status"] if a.get("icp") else "n/a"
        brk_lbl = _fmt_break(a["break_test"]["break_value"]) if a.get("break_test") else "n/a"
        brk_p = f"{a['break_test']['pvalue']:.3f}" if a.get("break_test") else "n/a"
        rows_html.append(
            f'<tr data-law="{html.escape(a["name"].lower())}" data-dataset="{dataset}" data-verdict="{verdict}" data-score="{score:.4f}" data-n="{a["n_obs"]}" data-loeo="{loeo:.4f}">'
            f'<td><a href="#law-{html.escape(a["name"])}">{html.escape(a["name"])}</a></td>'
            f'<td class="small mono">{dataset}</td>'
            f'<td><span class="tag tag-{verdict}">{verdict}</span></td>'
            f'<td>{_svg_bar(score, verdict)} <span class="num">{score:.2f}</span></td>'
            f'<td class="num">{a["n_obs"]}</td>'
            f'<td class="num">{a["n_envs"]}</td>'
            f'<td class="num">{loeo:+.3f}</td>'
            f'<td class="num">{het_p:.4f}</td>'
            f'<td class="num">{html.escape(brk_lbl)} ({brk_p})</td>'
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
        anchor_svg = _svg_anchor_curve(a.get("anchor_curve", []), primary_pred)
        rolling_svg = _svg_rolling(a.get("rolling", []))

        phase_html = ""
        if a.get("phase"):
            ph = a["phase"]
            phase_html = (
                f'<p class="small">Slope by <code>{html.escape(ph["regime_col"])}</code> bin for <code>{html.escape(ph["predictor"])}</code></p>'
                f'<div class="svg-wrap">{_svg_phase(ph)}</div>'
            )
        anchor_html = f'<p class="small">Anchor path for <code>{html.escape(primary_pred)}</code></p><div class="svg-wrap">{anchor_svg}</div>' if anchor_svg else ""
        rolling_html = f'<p class="small">Rolling slope for <code>{html.escape(primary_pred)}</code> (95% band)</p><div class="svg-wrap">{rolling_svg}</div>' if rolling_svg else ""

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
            f'<section class="card law-card" id="law-{html.escape(a["name"])}" data-dataset="{dataset}" data-verdict="{verdict}" data-law="{html.escape(a["name"].lower())}">'
            f'<div class="card-head"><h3>{html.escape(a["name"])}</h3>'
            f'<span class="tag tag-{verdict}">{verdict} ({score:.2f})</span></div>'
            f'<p class="mono small">{dataset} &nbsp;|&nbsp; {html.escape(a["target"])} ~ {html.escape(" + ".join(a["predictors"]))} &nbsp;|&nbsp; env: {html.escape(a["env_col"])}</p>'
            f'<p class="small">Slope by environment for <code>{html.escape(primary_pred)}</code> (green line: pooled {pooled_c:.4f})</p>'
            f'<div class="svg-wrap">{forest}</div>'
            f"{phase_html}{anchor_html}{rolling_html}"
            f'<table><thead><tr><th>env</th><th>n</th><th>coef</th><th>se</th><th>r2</th><th>loeo r2</th></tr></thead>'
            f"<tbody>{''.join(env_rows)}</tbody></table>"
            f"</section>"
        )

    lb_html = '<p>Run with <code>--include-leaderboard</code> to populate.</p>'
    if leaderboard:
        s_rows = []
        for item in leaderboard.get("summary", []):
            s_rows.append(
                f"<tr><td>{html.escape(item['model'])}</td>"
                f"<td class=\"num\">{item['mean_ood_rmse']:.4f}</td>"
                f"<td class=\"num\">{item['mean_ood_r2']:+.4f}</td>"
                f"<td class=\"num\">{item['mean_cov90']:.3f}</td>"
                f"<td class=\"num\">{item['tasks']}</td></tr>"
            )
        t_rows = []
        for t in leaderboard.get("tasks", []):
            top = t["models"][0]
            t_rows.append(
                f"<tr><td>{html.escape(t['task'])}</td>"
                f"<td class=\"num\">{t['n_train']} &rarr; {t['n_test']}</td>"
                f"<td>{html.escape(top['model'])}</td>"
                f"<td class=\"num\">{top['ood_rmse']:.4f}</td>"
                f"<td class=\"num\">{top['ood_r2']:+.3f}</td>"
                f"<td class=\"num\">{top['cov90']:.3f}</td></tr>"
            )
        lb_html = (
            '<h2>Real-data zero-shot OOD leaderboard</h2>'
            '<table><thead><tr><th>model</th><th>mean ood rmse</th><th>mean ood r2</th><th>mean 90% cov</th><th>tasks</th></tr></thead>'
            f"<tbody>{''.join(s_rows)}</tbody></table>"
            '<h3>Task winners</h3>'
            '<table><thead><tr><th>task</th><th>train &rarr; test</th><th>winner</th><th>rmse</th><th>r2</th><th>90% cov</th></tr></thead>'
            f"<tbody>{''.join(t_rows)}</tbody></table>"
        )

    disc_html = '<p>Run with <code>--include-discover</code> to populate.</p>'
    if discoveries:
        cards = []
        for d in discoveries:
            b = d["best"]
            p_rows = "".join(
                f"<tr><td class=\"num\">{p['complexity']}</td>"
                f"<td class=\"mono small\">{html.escape(p['expression'])}</td>"
                f"<td class=\"num\">{p['worst_env_rmse']:.4f}</td>"
                f"<td class=\"num\">{p['holdout_rmse'] if p.get('holdout_rmse') is not None else 'n/a'}</td>"
                f"<td class=\"num\">{p['holdout_r2'] if p.get('holdout_r2') is not None else 'n/a'}</td></tr>"
                for p in d.get("pareto", [])
            )
            cards.append(
                f'<section class="card">'
                f'<div class="card-head"><h3>{html.escape(d["name"])}</h3><span class="small mono">holdout: {html.escape(d["holdout"])}</span></div>'
                f'<p class="mono small">{html.escape(b["expression"])}</p>'
                f'<table><thead><tr><th>terms</th><th>equation</th><th>worst env rmse</th><th>holdout rmse</th><th>holdout r2</th></tr></thead>'
                f"<tbody>{p_rows}</tbody></table></section>"
            )
        disc_html = '<h2>AutoLaw discovered equations</h2>' + "".join(cards)

    bench_html = '<p>Run with <code>--include-bench</code> to populate.</p>'
    if bench:
        b_rows = []
        for item in bench.get("summary", []):
            f1 = f"{item['mean_parent_f1']:.3f}" if item.get("mean_parent_f1") is not None else "n/a"
            b_rows.append(
                f"<tr><td>{html.escape(item['model'])}</td>"
                f"<td class=\"num\">{item['mean_holdout_rmse']:.4f}</td>"
                f"<td class=\"num\">{item['mean_holdout_r2']:+.4f}</td>"
                f"<td class=\"num\">{f1}</td></tr>"
            )
        w_rows = []
        for w in bench.get("worlds", []):
            nl = f" (nl: {w['nonlinear_icp_estimate']})" if w.get("nonlinear_icp_estimate") is not None else ""
            w_rows.append(
                f"<tr><td>{html.escape(w['world'])}</td>"
                f"<td>{html.escape(w['true_verdict'])}</td>"
                f"<td>{html.escape(w['audit_verdict'])}</td>"
                f"<td class=\"num\">{w['autonomy_score']:.2f}</td>"
                f"<td>{html.escape(str(w['icp_status']))}</td>"
                f"<td class=\"mono small\">{html.escape(str(w['icp_estimate']) + nl)}</td></tr>"
            )
        bench_html = (
            '<h2>Synthetic benchmark (10 worlds)</h2>'
            '<table><thead><tr><th>model</th><th>mean ood rmse</th><th>mean ood r2</th><th>mean parent f1</th></tr></thead>'
            f"<tbody>{''.join(b_rows)}</tbody></table>"
            '<h3>Per-world audit</h3>'
            '<table><thead><tr><th>world</th><th>expected</th><th>audit</th><th>score</th><th>icp status</th><th>icp set</th></tr></thead>'
            f"<tbody>{''.join(w_rows)}</tbody></table>"
        )

    cf_section_html = (
        '<h2>Counterfactual shock comparison (gamma=5, 90% conformal)</h2>'
        '<div class="sim-box">'
        '<label>Law <select id="simLaw"></select></label> '
        '<label>Shock <input id="simShock" type="range" min="-10" max="10" step="0.5" value="2"> <span id="simShockVal" class="mono">2</span></label>'
        '<div id="simOut" class="mono small" style="margin-top:8px;"></div>'
        '</div>'
        '<table><thead><tr><th>law</th><th>shock</th><th>ols delta</th><th>anchor delta</th><th>anchor 90% interval</th><th>sign flip</th></tr></thead>'
        f"<tbody>{''.join(cf_rows_html)}</tbody></table>"
    ) if cf_rows_html else "<p>No shock definitions found.</p>"

    ds_opts = "".join(f'<option value="{html.escape(d)}">{html.escape(d)}</option>' for d in datasets)
    v_opts = "".join(f'<option value="{html.escape(v)}">{html.escape(v)}</option>' for v in verdicts)
    counts = {v: sum(1 for a in audits if a["verdict"] == v) for v in verdicts}
    stat_pills = " ".join(f'<span class="tag tag-{html.escape(v)}">{html.escape(v)}: {n}</span>' for v, n in counts.items())

    payload_json = json.dumps(
        {"audits": audits, "bench": bench, "leaderboard": leaderboard, "discoveries": discoveries}
    ).replace("</", "<\\/")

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
    --accent: #1f4f78;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--bg);
    color: var(--ink);
    font: 14px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }}
  main {{ max-width: 1080px; margin: 0 auto; padding: 28px 20px 64px; }}
  h1 {{ font-size: 26px; margin: 0 0 4px; letter-spacing: -0.02em; }}
  h2 {{ font-size: 17px; margin: 22px 0 10px; border-bottom: 1px solid var(--border); padding-bottom: 6px; }}
  h3 {{ font-size: 15px; margin: 0; }}
  p {{ margin: 6px 0 12px; color: var(--muted); }}
  a {{ color: var(--accent); text-decoration: none; }}
  a:hover {{ text-decoration: underline; }}
  .tabs {{ display: flex; flex-wrap: wrap; gap: 6px; border-bottom: 1px solid var(--border); margin: 16px 0 18px; padding-bottom: 8px; }}
  .tab {{ padding: 6px 12px; border: 1px solid var(--border); border-radius: 4px; background: var(--panel); cursor: pointer; font-size: 13px; color: var(--ink); }}
  .tab.active {{ background: var(--ink); color: #fff; border-color: var(--ink); }}
  .panel {{ display: none; }}
  .panel.active {{ display: block; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 8px; margin: 10px 0 12px; align-items: center; }}
  input, select {{ padding: 5px 8px; border: 1px solid var(--border); border-radius: 4px; background: var(--panel); font-size: 13px; }}
  .sim-box {{ background: var(--panel); border: 1px solid var(--border); border-radius: 6px; padding: 12px 14px; margin-bottom: 14px; }}
  table {{ width: 100%; border-collapse: collapse; background: var(--panel); border: 1px solid var(--border); margin: 8px 0 16px; }}
  th, td {{ padding: 6px 9px; border-bottom: 1px solid var(--border); text-align: left; font-size: 12.5px; }}
  th {{ font-weight: 600; background: #f2f2ec; cursor: pointer; user-select: none; }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .small {{ font-size: 12px; }}
  .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 6px; padding: 14px 16px; margin: 14px 0; }}
  .card-head {{ display: flex; justify-content: space-between; align-items: center; gap: 12px; }}
  .svg-wrap {{ overflow-x: auto; margin: 6px 0 10px; }}
  .tag {{ display: inline-block; padding: 2px 7px; border-radius: 3px; font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.03em; }}
  .tag-invariant {{ background: #e3f2ec; color: #1b5e46; }}
  .tag-conditional {{ background: #f6ecd4; color: #7a5200; }}
  .tag-fragile {{ background: #f9e4e2; color: #8c2020; }}
  .tag-spurious {{ background: #f1d8da; color: #73111a; }}
  .tag-unidentified {{ background: #e9e9e5; color: #474742; }}
  .meta-bar {{ display: flex; flex-wrap: wrap; gap: 6px; margin: 8px 0 4px; }}
  code {{ background: #efefea; padding: 1px 4px; border-radius: 3px; font-size: 12px; }}
</style>
</head>
<body>
<main>
  <h1>constance</h1>
  <p>Cross-environment invariance audits for macroeconomic relationships. Data from World Bank, BIS, US BEA, Eurostat, MoSPI eSankhyiki, and NASA POWER.</p>
  <div class="meta-bar">{stat_pills}</div>

  <div class="tabs">
    <button class="tab active" data-tab="laws">Laws ({len(audits)})</button>
    <button class="tab" data-tab="leaderboard">Real OOD Leaderboard</button>
    <button class="tab" data-tab="discover">AutoLaw Discovery</button>
    <button class="tab" data-tab="counterfactuals">Counterfactuals</button>
    <button class="tab" data-tab="bench">Synthetic Bench</button>
  </div>

  <div class="panel active" id="tab-laws">
    <div class="controls">
      <input id="qLaw" type="search" placeholder="Search laws..."/>
      <select id="fDataset"><option value="">All datasets</option>{ds_opts}</select>
      <select id="fVerdict"><option value="">All verdicts</option>{v_opts}</select>
    </div>
    <table id="lawTable">
      <thead>
        <tr>
          <th data-sort="law">law</th><th data-sort="dataset">dataset</th><th data-sort="verdict">verdict</th>
          <th data-sort="score">score</th><th data-sort="n">n</th><th>envs</th>
          <th data-sort="loeo">loeo r2</th><th>het p</th><th>sup-wald break</th><th>icp</th>
        </tr>
      </thead>
      <tbody>{''.join(rows_html)}</tbody>
    </table>
    <h2>Breakdown by environment</h2>
    {''.join(details_html)}
  </div>

  <div class="panel" id="tab-leaderboard">{lb_html}</div>
  <div class="panel" id="tab-discover">{disc_html}</div>
  <div class="panel" id="tab-counterfactuals">{cf_section_html}</div>
  <div class="panel" id="tab-bench">{bench_html}</div>
</main>
<script>
window.__CONSTANCE_DATA__ = {payload_json};
(function () {{
  const tabs = document.querySelectorAll('.tab');
  const panels = document.querySelectorAll('.panel');
  tabs.forEach(btn => btn.addEventListener('click', () => {{
    tabs.forEach(b => b.classList.remove('active'));
    panels.forEach(p => p.classList.remove('active'));
    btn.classList.add('active');
    document.getElementById('tab-' + btn.dataset.tab).classList.add('active');
  }}));

  const q = document.getElementById('qLaw');
  const fd = document.getElementById('fDataset');
  const fv = document.getElementById('fVerdict');
  const rows = Array.from(document.querySelectorAll('#lawTable tbody tr'));
  const cards = Array.from(document.querySelectorAll('.law-card'));

  function applyFilters() {{
    const s = q.value.trim().toLowerCase();
    const d = fd.value;
    const v = fv.value;
    rows.forEach(r => {{
      const ok = (!s || r.dataset.law.includes(s)) && (!d || r.dataset.dataset === d) && (!v || r.dataset.verdict === v);
      r.style.display = ok ? '' : 'none';
    }});
    cards.forEach(c => {{
      const ok = (!s || c.dataset.law.includes(s)) && (!d || c.dataset.dataset === d) && (!v || c.dataset.verdict === v);
      c.style.display = ok ? '' : 'none';
    }});
  }}
  [q, fd, fv].forEach(el => el.addEventListener('input', applyFilters));

  document.querySelectorAll('#lawTable th[data-sort]').forEach(th => {{
    let dir = -1;
    th.addEventListener('click', () => {{
      const k = th.dataset.sort;
      dir = -dir;
      const tbody = document.querySelector('#lawTable tbody');
      rows.sort((a, b) => {{
        const va = a.dataset[k], vb = b.dataset[k];
        const na = Number(va), nb = Number(vb);
        if (!Number.isNaN(na) && !Number.isNaN(nb)) return (na - nb) * dir;
        return String(va).localeCompare(String(vb)) * dir;
      }}).forEach(r => tbody.appendChild(r));
    }});
  }});

  const audits = (window.__CONSTANCE_DATA__.audits || []).filter(a => a.counterfactual);
  const sel = document.getElementById('simLaw');
  const rng = document.getElementById('simShock');
  const lbl = document.getElementById('simShockVal');
  const out = document.getElementById('simOut');
  if (sel && audits.length) {{
    audits.forEach((a, i) => {{
      const opt = document.createElement('option');
      opt.value = i;
      const k = Object.keys(a.counterfactual.shocks)[0];
      opt.textContent = a.name + ' (' + k + ')';
      sel.appendChild(opt);
    }});
    function updateSim() {{
      const a = audits[Number(sel.value)];
      const cf = a.counterfactual;
      const k = Object.keys(cf.shocks)[0];
      const d = Number(rng.value);
      lbl.textContent = (d >= 0 ? '+' : '') + d.toFixed(1) + ' on ' + k;
      const olsD = cf.pooled_ols.coef[k] * d;
      const arD = cf.anchor.coef[k] * d;
      const flip = (Math.abs(olsD) > 1e-9 && Math.abs(arD) > 1e-9 && Math.sign(olsD) !== Math.sign(arD));
      out.textContent = 'pooled_ols delta: ' + olsD.toFixed(4) + '  |  anchor(gamma=5) delta: ' + arD.toFixed(4) + (flip ? '  |  SIGN FLIP' : '');
    }}
    sel.addEventListener('change', updateSim);
    rng.addEventListener('input', updateSim);
    updateSim();
  }}
}})();
</script>
</body>
</html>
"""


def write_atlas(
    out_path: Path | str,
    audits: list[dict[str, Any]],
    bench: dict[str, Any] | None = None,
    leaderboard: dict[str, Any] | None = None,
    discoveries: list[dict[str, Any]] | None = None,
) -> Path:
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(
        render_atlas_html(audits, bench=bench, leaderboard=leaderboard, discoveries=discoveries),
        encoding="utf-8",
    )
    return dest
