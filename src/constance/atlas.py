from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any


def _json_default(obj: Any) -> Any:
    if hasattr(obj, "item"):
        return obj.item()
    return str(obj)


def _fmt_break(val: Any) -> str:
    if val is None:
        return "n/a"
    try:
        f = float(val)
        return str(int(round(f))) if abs(f - round(f)) < 1e-6 else f"{f:.2f}"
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
        f'<svg width="88" height="10" viewBox="0 0 88 10" aria-hidden="true">'
        f'<rect x="0" y="1" width="88" height="8" rx="2" fill="var(--track)"/>'
        f'<rect x="0" y="1" width="{pct * 0.88:.1f}" height="8" rx="2" fill="{color}"/>'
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
    lo -= span * 0.12
    hi += span * 0.12
    w, row_h, left_w, right_w = 560, 22, 175, 355
    h = 26 + row_h * len(pts)

    def xp(val: float) -> float:
        return left_w + (val - lo) / (hi - lo) * right_w

    zx, px = xp(0.0), xp(pooled_coef)
    parts = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img">']
    parts.append(f'<line x1="{zx:.1f}" y1="6" x2="{zx:.1f}" y2="{h - 16}" stroke="#b8b8b0" stroke-dasharray="3,3"/>')
    parts.append(f'<line x1="{px:.1f}" y1="6" x2="{px:.1f}" y2="{h - 16}" stroke="#1f6f54" stroke-opacity="0.6" stroke-width="1.5"/>')
    for i, r in enumerate(pts):
        y = 16 + i * row_h
        c, se = r[key_c], r[key_s]
        lbl = html.escape(str(r["env"])[:24])
        parts.append(f'<text x="{left_w - 8}" y="{y + 4}" text-anchor="end" font-size="11" fill="var(--muted)">{lbl}</text>')
        parts.append(f'<line x1="{xp(c - 1.96 * se):.1f}" y1="{y}" x2="{xp(c + 1.96 * se):.1f}" y2="{y}" stroke="var(--ink)" stroke-width="1.5"/>')
        parts.append(f'<circle cx="{xp(c):.1f}" cy="{y}" r="3.2" fill="var(--ink)"/>')
    parts.append(f'<text x="{left_w}" y="{h - 3}" font-size="10" fill="var(--muted)">{lo:.3g}</text>')
    parts.append(f'<text x="{zx:.1f}" y="{h - 3}" text-anchor="middle" font-size="10" fill="var(--muted)">0</text>')
    parts.append(f'<text x="{left_w + right_w}" y="{h - 3}" text-anchor="end" font-size="10" fill="var(--muted)">{hi:.3g}</text>')
    parts.append("</svg>")
    return "".join(parts)


def _svg_anchor_curve(anchor_curve: list[dict[str, Any]], predictor: str) -> str:
    if len(anchor_curve) < 2:
        return ""
    ys = [float(pt["coef"][predictor]) for pt in anchor_curve if predictor in pt["coef"]]
    if len(ys) < 2:
        return ""
    lo, hi = min(min(ys), 0.0), max(max(ys), 0.0)
    span = hi - lo if hi > lo else 1.0
    lo -= span * 0.14
    hi += span * 0.14
    w, h, pl, pr, pt_pad, pb = 560, 120, 48, 20, 12, 24
    pw, ph = w - pl - pr, h - pt_pad - pb

    def xp(i: int) -> float:
        return pl + (i / (len(anchor_curve) - 1)) * pw

    def yp(v: float) -> float:
        return pt_pad + (1.0 - (v - lo) / (hi - lo)) * ph

    zy = yp(0.0)
    line = " ".join(f"{xp(i):.1f},{yp(v):.1f}" for i, v in enumerate(ys))
    parts = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img">']
    parts.append(f'<line x1="{pl}" y1="{zy:.1f}" x2="{w - pr}" y2="{zy:.1f}" stroke="#b8b8b0" stroke-dasharray="3,3"/>')
    parts.append(f'<polyline fill="none" stroke="#1f4f78" stroke-width="2" points="{line}"/>')
    for i, (pt, v) in enumerate(zip(anchor_curve, ys)):
        parts.append(f'<circle cx="{xp(i):.1f}" cy="{yp(v):.1f}" r="3" fill="#1f4f78"/>')
        parts.append(f'<text x="{xp(i):.1f}" y="{h - 7}" text-anchor="middle" font-size="9" fill="var(--muted)">{pt["gamma"]:g}</text>')
    parts.append(f'<text x="{pl - 6}" y="{pt_pad + 8}" text-anchor="end" font-size="9" fill="var(--muted)">{hi:.3g}</text>')
    parts.append(f'<text x="{pl - 6}" y="{pt_pad + ph}" text-anchor="end" font-size="9" fill="var(--muted)">{lo:.3g}</text>')
    parts.append("</svg>")
    return "".join(parts)


def _svg_rolling(rolling: list[dict[str, Any]]) -> str:
    if len(rolling) < 2:
        return ""
    lo = min(min(r["coef"] - 1.96 * r["se"] for r in rolling), 0.0)
    hi = max(max(r["coef"] + 1.96 * r["se"] for r in rolling), 0.0)
    span = hi - lo if hi > lo else 1.0
    lo -= span * 0.1
    hi += span * 0.1
    w, h, pl, pr, pt_pad, pb = 560, 120, 48, 20, 12, 22
    pw, ph = w - pl - pr, h - pt_pad - pb

    def xp(i: int) -> float:
        return pl + (i / (len(rolling) - 1)) * pw

    def yp(v: float) -> float:
        return pt_pad + (1.0 - (v - lo) / (hi - lo)) * ph

    top = [f"{xp(i):.1f},{yp(r['coef'] + 1.96 * r['se']):.1f}" for i, r in enumerate(rolling)]
    bot = [f"{xp(i):.1f},{yp(rolling[i]['coef'] - 1.96 * rolling[i]['se']):.1f}" for i in range(len(rolling) - 1, -1, -1)]
    line = " ".join(f"{xp(i):.1f},{yp(r['coef']):.1f}" for i, r in enumerate(rolling))
    parts = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img">']
    parts.append(f'<polygon points="{" ".join(top + bot)}" fill="#1f6f54" fill-opacity="0.16"/>')
    parts.append(f'<line x1="{pl}" y1="{yp(0.0):.1f}" x2="{w - pr}" y2="{yp(0.0):.1f}" stroke="#b8b8b0" stroke-dasharray="3,3"/>')
    parts.append(f'<polyline fill="none" stroke="#1f6f54" stroke-width="2" points="{line}"/>')
    parts.append(f'<text x="{pl}" y="{h - 5}" font-size="9" fill="var(--muted)">{_fmt_break(rolling[0]["mid"])}</text>')
    parts.append(f'<text x="{w - pr}" y="{h - 5}" text-anchor="end" font-size="9" fill="var(--muted)">{_fmt_break(rolling[-1]["mid"])}</text>')
    parts.append(f'<text x="{pl - 6}" y="{pt_pad + 8}" text-anchor="end" font-size="9" fill="var(--muted)">{hi:.3g}</text>')
    parts.append(f'<text x="{pl - 6}" y="{pt_pad + ph}" text-anchor="end" font-size="9" fill="var(--muted)">{lo:.3g}</text>')
    parts.append("</svg>")
    return "".join(parts)


def _svg_phase(phase: dict[str, Any]) -> str:
    cells = phase.get("cells", [])
    if not cells:
        return ""
    colors = {"holds": "#1f6f54", "shifted": "#9a6700", "weak": "#8b8b82", "flipped": "#a4262c"}
    w = 560
    cw = w / len(cells)
    parts = [f'<svg width="{w}" height="64" viewBox="0 0 {w} 64" role="img">']
    for i, c in enumerate(cells):
        x = i * cw
        col = colors.get(c["status"], "#8b8b82")
        parts.append(f'<rect x="{x + 2:.1f}" y="4" width="{cw - 4:.1f}" height="28" rx="3" fill="{col}" fill-opacity="0.18" stroke="{col}"/>')
        parts.append(f'<text x="{x + cw / 2:.1f}" y="22" text-anchor="middle" font-size="11" font-family="ui-monospace, monospace" fill="var(--ink)">{c["coef"]:+.3f}</text>')
        parts.append(f'<text x="{x + cw / 2:.1f}" y="46" text-anchor="middle" font-size="10" fill="var(--muted)">{html.escape(str(c["bin"])[:16])}</text>')
        parts.append(f'<text x="{x + cw / 2:.1f}" y="58" text-anchor="middle" font-size="9" fill="{col}">{html.escape(c["status"])}</text>')
    parts.append("</svg>")
    return "".join(parts)


def _svg_irf(irf: dict[str, Any]) -> str:
    pts = irf.get("points", [])
    if len(pts) < 2:
        return ""
    w, h, pl, pr, pt_pad, pb = 620, 175, 52, 22, 16, 26
    pw, ph = w - pl - pr, h - pt_pad - pb
    is_sd = bool(irf.get("state_dependent"))
    if is_sd:
        vals = [p["state0_coef"] - 1.645 * p["state0_se"] for p in pts] + [p["state0_coef"] + 1.645 * p["state0_se"] for p in pts]
        vals += [p["state1_coef"] - 1.645 * p["state1_se"] for p in pts] + [p["state1_coef"] + 1.645 * p["state1_se"] for p in pts] + [0.0]
    else:
        vals = [p["ci90_low"] for p in pts] + [p["ci90_high"] for p in pts] + [0.0]
    lo, hi = min(vals), max(vals)
    span = hi - lo if hi > lo else 1.0
    lo -= span * 0.1
    hi += span * 0.1

    def xp(i: int) -> float:
        return pl + (i / (len(pts) - 1)) * pw

    def yp(v: float) -> float:
        return pt_pad + (1.0 - (v - lo) / (hi - lo)) * ph

    parts = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img">']
    parts.append(f'<line x1="{pl}" y1="{yp(0.0):.1f}" x2="{w - pr}" y2="{yp(0.0):.1f}" stroke="#b8b8b0" stroke-dasharray="3,3"/>')
    if is_sd:
        for key, col in (("state0", "#1f4f78"), ("state1", "#a4262c")):
            top = [f"{xp(i):.1f},{yp(p[key + '_coef'] + 1.645 * p[key + '_se']):.1f}" for i, p in enumerate(pts)]
            bot = [f"{xp(i):.1f},{yp(pts[i][key + '_coef'] - 1.645 * pts[i][key + '_se']):.1f}" for i in range(len(pts) - 1, -1, -1)]
            line = " ".join(f"{xp(i):.1f},{yp(p[key + '_coef']):.1f}" for i, p in enumerate(pts))
            parts.append(f'<polygon points="{" ".join(top + bot)}" fill="{col}" fill-opacity="0.14"/>')
            parts.append(f'<polyline fill="none" stroke="{col}" stroke-width="2" points="{line}"/>')
        parts.append(f'<text x="{w - pr}" y="{pt_pad + 10}" text-anchor="end" font-size="10" fill="#1f4f78">{html.escape(irf.get("state0_label", "S0"))} (blue) vs <tspan fill="#a4262c">{html.escape(irf.get("state1_label", "S1"))} (red)</tspan></text>')
    else:
        top90 = [f"{xp(i):.1f},{yp(p['ci90_high']):.1f}" for i, p in enumerate(pts)]
        bot90 = [f"{xp(i):.1f},{yp(pts[i]['ci90_low']):.1f}" for i in range(len(pts) - 1, -1, -1)]
        top68 = [f"{xp(i):.1f},{yp(p['ci68_high']):.1f}" for i, p in enumerate(pts)]
        bot68 = [f"{xp(i):.1f},{yp(pts[i]['ci68_low']):.1f}" for i in range(len(pts) - 1, -1, -1)]
        line = " ".join(f"{xp(i):.1f},{yp(p['coef']):.1f}" for i, p in enumerate(pts))
        parts.append(f'<polygon points="{" ".join(top90 + bot90)}" fill="#1f4f78" fill-opacity="0.13"/>')
        parts.append(f'<polygon points="{" ".join(top68 + bot68)}" fill="#1f4f78" fill-opacity="0.22"/>')
        parts.append(f'<polyline fill="none" stroke="#1f4f78" stroke-width="2.2" points="{line}"/>')
    for i, p in enumerate(pts):
        if len(pts) <= 10 or i % 2 == 0 or i == len(pts) - 1:
            parts.append(f'<text x="{xp(i):.1f}" y="{h - 7}" text-anchor="middle" font-size="9" fill="var(--muted)">{p["h"]}</text>')
    parts.append(f'<text x="{pl - 6}" y="{pt_pad + 8}" text-anchor="end" font-size="9" fill="var(--muted)">{hi:.3g}</text>')
    parts.append(f'<text x="{pl - 6}" y="{pt_pad + ph}" text-anchor="end" font-size="9" fill="var(--muted)">{lo:.3g}</text>')
    parts.append("</svg>")
    return "".join(parts)


def _svg_quantile(q: dict[str, Any]) -> str:
    taus = q.get("taus", [])
    envs = q.get("env_profiles", {})
    if not taus or not envs:
        return ""
    palette = ["#1f4f78", "#1f6f54", "#9a6700", "#a4262c", "#6e40c9", "#5c5c55"]
    vals = [0.0] + [v for m in envs.values() for v in m.values()]
    lo, hi = min(vals), max(vals)
    span = hi - lo if hi > lo else 1.0
    lo -= span * 0.12
    hi += span * 0.12
    w, h, pl, pr, pt_pad, pb = 600, 175, 52, 130, 14, 24
    pw, ph = w - pl - pr, h - pt_pad - pb

    def xp(i: int) -> float:
        return pl + (i / max(len(taus) - 1, 1)) * pw

    def yp(v: float) -> float:
        return pt_pad + (1.0 - (v - lo) / (hi - lo)) * ph

    parts = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img">']
    parts.append(f'<line x1="{pl}" y1="{yp(0.0):.1f}" x2="{w - pr}" y2="{yp(0.0):.1f}" stroke="#b8b8b0" stroke-dasharray="3,3"/>')
    for idx, (env, mp) in enumerate(envs.items()):
        col = palette[idx % len(palette)]
        pts = [(i, mp[f"{t:.2f}"]) for i, t in enumerate(taus) if f"{t:.2f}" in mp]
        if len(pts) < 2:
            continue
        line = " ".join(f"{xp(i):.1f},{yp(v):.1f}" for i, v in pts)
        parts.append(f'<polyline fill="none" stroke="{col}" stroke-width="2" points="{line}"/>')
        for i, v in pts:
            parts.append(f'<circle cx="{xp(i):.1f}" cy="{yp(v):.1f}" r="2.6" fill="{col}"/>')
        parts.append(f'<text x="{w - pr + 8}" y="{pt_pad + 14 + idx * 14}" font-size="10" fill="{col}">{html.escape(env[:18])}</text>')
    for i, t in enumerate(taus):
        parts.append(f'<text x="{xp(i):.1f}" y="{h - 6}" text-anchor="middle" font-size="9" fill="var(--muted)">{t:.2f}</text>')
    parts.append(f'<text x="{pl - 6}" y="{pt_pad + 8}" text-anchor="end" font-size="9" fill="var(--muted)">{hi:.3g}</text>')
    parts.append(f'<text x="{pl - 6}" y="{pt_pad + ph}" text-anchor="end" font-size="9" fill="var(--muted)">{lo:.3g}</text>')
    parts.append("</svg>")
    return "".join(parts)


def _svg_spec_curve(sc: dict[str, Any]) -> str:
    specs = sc.get("specs", [])
    if len(specs) < 2:
        return ""
    lo = min(min(s["coef"] - 1.96 * s["se"] for s in specs), 0.0)
    hi = max(max(s["coef"] + 1.96 * s["se"] for s in specs), 0.0)
    span = hi - lo if hi > lo else 1.0
    lo -= span * 0.08
    hi += span * 0.08
    w, h, pl, pr, pt_pad, pb = 620, 150, 56, 20, 14, 22
    pw, ph = w - pl - pr, h - pt_pad - pb

    def xp(i: int) -> float:
        return pl + (i / (len(specs) - 1)) * pw

    def yp(v: float) -> float:
        return pt_pad + (1.0 - (v - lo) / (hi - lo)) * ph

    parts = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img">']
    parts.append(f'<line x1="{pl}" y1="{yp(0.0):.1f}" x2="{w - pr}" y2="{yp(0.0):.1f}" stroke="#b8b8b0" stroke-dasharray="3,3"/>')
    parts.append(f'<line x1="{pl}" y1="{yp(sc["median_coef"]):.1f}" x2="{w - pr}" y2="{yp(sc["median_coef"]):.1f}" stroke="#9a6700" stroke-width="1.2" stroke-dasharray="4,2"/>')
    for i, s in enumerate(specs):
        col = "#1f6f54" if s["pvalue"] < 0.05 else "#8b8b82"
        x = xp(i)
        parts.append(f'<line x1="{x:.1f}" y1="{yp(s["coef"] - 1.96 * s["se"]):.1f}" x2="{x:.1f}" y2="{yp(s["coef"] + 1.96 * s["se"]):.1f}" stroke="{col}" stroke-opacity="0.35"/>')
        parts.append(f'<circle cx="{x:.1f}" cy="{yp(s["coef"]):.1f}" r="2.2" fill="{col}"/>')
    parts.append(f'<text x="{pl - 6}" y="{pt_pad + 8}" text-anchor="end" font-size="9" fill="var(--muted)">{hi:.3g}</text>')
    parts.append(f'<text x="{pl - 6}" y="{pt_pad + ph}" text-anchor="end" font-size="9" fill="var(--muted)">{lo:.3g}</text>')
    parts.append(f'<text x="{pl + pw / 2:.1f}" y="{h - 4}" text-anchor="middle" font-size="9" fill="var(--muted)">{len(specs)} specifications (green: p &lt; 0.05, dashed: median {sc["median_coef"]:+.4f})</text>')
    parts.append("</svg>")
    return "".join(parts)


def _svg_event_study(es: dict[str, Any]) -> str:
    ev = es.get("events", [])
    if len(ev) < 2:
        return ""
    vals = [e["ci_low"] for e in ev] + [e["ci_high"] for e in ev] + [0.0]
    lo, hi = min(vals), max(vals)
    span = hi - lo if hi > lo else 1.0
    lo -= span * 0.1
    hi += span * 0.1
    w, h, pl, pr, pt_pad, pb = 620, 180, 52, 22, 20, 26
    pw, ph = w - pl - pr, h - pt_pad - pb

    def xp(i: int) -> float:
        return pl + (i / (len(ev) - 1)) * pw

    def yp(v: float) -> float:
        return pt_pad + (1.0 - (v - lo) / (hi - lo)) * ph

    parts = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img">']
    parts.append(f'<line x1="{pl}" y1="{yp(0.0):.1f}" x2="{w - pr}" y2="{yp(0.0):.1f}" stroke="#b8b8b0" stroke-dasharray="3,3"/>')
    ref_i = next((i for i, e in enumerate(ev) if e["k"] == es.get("ref_period", -1)), None)
    if ref_i is not None:
        rx = xp(ref_i)
        parts.append(f'<line x1="{rx:.1f}" y1="{pt_pad}" x2="{rx:.1f}" y2="{h - pb}" stroke="#9a6700" stroke-dasharray="3,2"/>')
    line = " ".join(f"{xp(i):.1f},{yp(e['coef']):.1f}" for i, e in enumerate(ev))
    parts.append(f'<polyline fill="none" stroke="#1f4f78" stroke-width="1.8" points="{line}"/>')
    for i, e in enumerate(ev):
        x = xp(i)
        col = "#9a6700" if e["k"] < 0 else "#1f6f54"
        parts.append(f'<line x1="{x:.1f}" y1="{yp(e["ci_low"]):.1f}" x2="{x:.1f}" y2="{yp(e["ci_high"]):.1f}" stroke="{col}" stroke-width="1.5"/>')
        parts.append(f'<circle cx="{x:.1f}" cy="{yp(e["coef"]):.1f}" r="3" fill="{col}"/>')
        parts.append(f'<text x="{x:.1f}" y="{h - 7}" text-anchor="middle" font-size="9" fill="var(--muted)">{e["k"]:+d}</text>')
    parts.append(f'<text x="{pl - 6}" y="{pt_pad + 8}" text-anchor="end" font-size="9" fill="var(--muted)">{hi:.3g}</text>')
    parts.append(f'<text x="{pl - 6}" y="{pt_pad + ph}" text-anchor="end" font-size="9" fill="var(--muted)">{lo:.3g}</text>')
    parts.append("</svg>")
    return "".join(parts)


def _svg_synth_control(sc: dict[str, Any]) -> str:
    ser = sc.get("series", [])
    if len(ser) < 2:
        return ""
    vals = [r["treated"] for r in ser] + [r["synthetic"] for r in ser]
    lo, hi = min(vals), max(vals)
    span = hi - lo if hi > lo else 1.0
    lo -= span * 0.1
    hi += span * 0.1
    w, h, pl, pr, pt_pad, pb = 620, 180, 52, 22, 20, 26
    pw, ph = w - pl - pr, h - pt_pad - pb

    def xp(i: int) -> float:
        return pl + (i / (len(ser) - 1)) * pw

    def yp(v: float) -> float:
        return pt_pad + (1.0 - (v - lo) / (hi - lo)) * ph

    parts = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img">']
    t_idx = next((i for i, r in enumerate(ser) if r["time"] >= sc["treat_time"]), None)
    if t_idx is not None:
        tx = xp(t_idx)
        parts.append(f'<line x1="{tx:.1f}" y1="{pt_pad}" x2="{tx:.1f}" y2="{h - pb}" stroke="#a4262c" stroke-dasharray="4,2"/>')
    t_line = " ".join(f"{xp(i):.1f},{yp(r['treated']):.1f}" for i, r in enumerate(ser))
    s_line = " ".join(f"{xp(i):.1f},{yp(r['synthetic']):.1f}" for i, r in enumerate(ser))
    parts.append(f'<polyline fill="none" stroke="#1f4f78" stroke-width="2.2" points="{t_line}"/>')
    parts.append(f'<polyline fill="none" stroke="#a4262c" stroke-width="2" stroke-dasharray="5,3" points="{s_line}"/>')
    for i, r in enumerate(ser):
        if i % 3 == 0 or i == len(ser) - 1:
            parts.append(f'<text x="{xp(i):.1f}" y="{h - 7}" text-anchor="middle" font-size="9" fill="var(--muted)">{int(r["time"])}</text>')
    parts.append(f'<text x="{w - pr}" y="{pt_pad + 10}" text-anchor="end" font-size="10" fill="#1f4f78">{html.escape(sc["treated_unit"])} (solid) vs <tspan fill="#a4262c">Synthetic (dashed)</tspan></text>')
    parts.append(f'<text x="{pl - 6}" y="{pt_pad + 8}" text-anchor="end" font-size="9" fill="var(--muted)">{hi:.3g}</text>')
    parts.append(f'<text x="{pl - 6}" y="{pt_pad + ph}" text-anchor="end" font-size="9" fill="var(--muted)">{lo:.3g}</text>')
    parts.append("</svg>")
    return "".join(parts)


def render_atlas_html(
    audits: list[dict[str, Any]],
    bench: dict[str, Any] | None = None,
    leaderboard: dict[str, Any] | None = None,
    discoveries: list[dict[str, Any]] | None = None,
    diagnostics: dict[str, Any] | None = None,
    cases: dict[str, Any] | None = None,
    title: str = "constance — empirical invariance atlas",
) -> str:
    rows_html, details_html, cf_rows_html = [], [], []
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
            cf_rows_html.append(
                f'<tr><td>{html.escape(a["name"])}</td><td class="mono small">{html.escape(shock_str)}</td>'
                f'<td class="num">{cf["pooled_ols"]["delta"]:+.3f}</td><td class="num">{cf["anchor"]["delta"]:+.3f}</td>'
                f'<td class="num">[{iv[0]:.2f}, {iv[1]:.2f}]</td><td>{"yes" if cf["sign_disagreement"] else "no"}</td></tr>'
            )

        primary_pred = a["predictors"][0]
        p_idx = a["pooled"]["names"].index(primary_pred)
        pooled_c = float(a["pooled"]["coef"][p_idx])
        forest = _svg_forest(a.get("env_table", []), primary_pred, pooled_c)
        anchor_svg = _svg_anchor_curve(a.get("anchor_curve", []), primary_pred)
        rolling_svg = _svg_rolling(a.get("rolling", []))
        phase_html = (
            f'<p class="small">Slope by <code>{html.escape(a["phase"]["regime_col"])}</code> bin</p><div class="svg-wrap">{_svg_phase(a["phase"])}</div>'
            if a.get("phase")
            else ""
        )
        anchor_html = f'<p class="small">Anchor path (0=FE, 1=OLS, large=IV)</p><div class="svg-wrap">{anchor_svg}</div>' if anchor_svg else ""
        rolling_html = f'<p class="small">Rolling slope (95% band)</p><div class="svg-wrap">{rolling_svg}</div>' if rolling_svg else ""
        env_rows = "".join(
            f"<tr><td>{html.escape(str(r['env']))}</td><td class=\"num\">{r['n_obs']}</td>"
            f"<td class=\"num\">{r.get(f'coef_{primary_pred}', '')}</td><td class=\"num\">{r.get(f'se_{primary_pred}', '')}</td>"
            f"<td class=\"num\">{r['r2']}</td><td class=\"num\">{r['loeo_r2']}</td></tr>"
            for r in a.get("env_table", [])
        )
        details_html.append(
            f'<section class="card law-card" id="law-{html.escape(a["name"])}" data-dataset="{dataset}" data-verdict="{verdict}" data-law="{html.escape(a["name"].lower())}">'
            f'<div class="card-head"><h3>{html.escape(a["name"])}</h3><span class="tag tag-{verdict}">{verdict} ({score:.2f})</span></div>'
            f'<p class="mono small">{dataset} | {html.escape(a["target"])} ~ {html.escape(" + ".join(a["predictors"]))} | env: {html.escape(a["env_col"])}</p>'
            f'<div class="svg-wrap">{forest}</div>{phase_html}{anchor_html}{rolling_html}'
            f'<table><thead><tr><th>env</th><th>n</th><th>coef</th><th>se</th><th>r2</th><th>loeo r2</th></tr></thead><tbody>{env_rows}</tbody></table></section>'
        )

    irf_html = "<p>Run with <code>--include-diagnostics</code> to populate.</p>"
    q_html = "<p>Run with <code>--include-diagnostics</code> to populate.</p>"
    sc_html = "<p>Run with <code>--include-diagnostics</code> to populate.</p>"
    bp_html = "<p>Run with <code>--include-diagnostics</code> to populate.</p>"
    if diagnostics:
        irf_html = '<h2>Jorda Local Projections impulse responses</h2>' + "".join(
            f'<section class="card"><h3>{html.escape(irf["title"])}</h3><p class="small mono">{html.escape(irf["name"])} | unit: {html.escape(irf.get("unit", "periods"))}</p><div class="svg-wrap">{_svg_irf(irf)}</div></section>'
            for irf in diagnostics.get("local_projections", [])
        )
        q_html = '<h2>Quantile tail-invariance profiles</h2>' + "".join(
            f'<section class="card"><div class="card-head"><h3>{html.escape(q["title"])}</h3>'
            f'<span class="tag {"tag-fragile" if q["tail_warning"] else "tag-invariant"}">tail ratio: {q["tail_instability_ratio"]:.2f}</span></div>'
            f'<p class="small mono">predictor: {html.escape(q["predictor"])} across quantiles 0.10 to 0.90</p>'
            f'<div class="svg-wrap">{_svg_quantile(q)}</div></section>'
            for q in diagnostics.get("quantile_profiles", [])
        )
        sc_html = '<h2>Specification curve analysis</h2>' + "".join(
            f'<section class="card"><div class="card-head"><h3>{html.escape(sc["name"])}</h3>'
            f'<span class="small mono">median {sc["median_coef"]:+.4f} | same sign {sc["share_same_sign"] * 100:.0f}% | p&lt;0.05 {sc["share_sig_5pct"] * 100:.0f}%</span></div>'
            f'<div class="svg-wrap">{_svg_spec_curve(sc)}</div></section>'
            for sc in diagnostics.get("spec_curves", [])
        )
        bp_rows = "".join(
            f'<tr><td>{html.escape(b["title"])}</td><td class="num">{b["n_obs"]}</td><td class="num">{b["optimal_breaks"]}</td>'
            f'<td class="mono small">{", ".join(_fmt_break(x) for x in b["breaks"]) or "none"}</td></tr>'
            for b in diagnostics.get("bai_perron", [])
        )
        fdr_rows = "".join(
            f'<tr><td>{html.escape(r["name"])}</td><td class="num">{r["het_p"]:.6f}</td><td class="num">{r["bh_q"]:.6f}</td>'
            f'<td class="num">{r["holm_p"]:.6f}</td><td>{"yes" if r["reject_fdr_05"] else "no"}</td></tr>'
            for r in diagnostics.get("multiple_testing", [])
        )
        bp_html = (
            '<h2>Bai-Perron multiple structural breaks (BIC-selected)</h2>'
            f'<table><thead><tr><th>series</th><th>n</th><th>optimal breaks</th><th>dates</th></tr></thead><tbody>{bp_rows}</tbody></table>'
            '<h2>Multiple-testing corrections (heterogeneity p-value)</h2>'
            f'<table><thead><tr><th>law</th><th>raw p</th><th>BH q</th><th>Holm p</th><th>FDR &lt; 5%</th></tr></thead><tbody>{fdr_rows}</tbody></table>'
        )

    lb_html = "<p>Run with <code>--include-leaderboard</code> to populate.</p>"
    if leaderboard:
        s_rows = "".join(
            f"<tr><td>{html.escape(r['model'])}</td><td class=\"num\">{r['mean_ood_rmse']:.4f}</td>"
            f"<td class=\"num\">{r['mean_ood_r2']:+.4f}</td><td class=\"num\">{r['mean_cov90']:.3f}</td><td class=\"num\">{r['tasks']}</td></tr>"
            for r in leaderboard.get("summary", [])
        )
        t_rows = "".join(
            f"<tr><td>{html.escape(t['task'])}</td><td class=\"num\">{t['n_train']} &rarr; {t['n_test']}</td>"
            f"<td>{html.escape(t['models'][0]['model'])}</td><td class=\"num\">{t['models'][0]['ood_rmse']:.4f}</td>"
            f"<td class=\"num\">{t['models'][0]['ood_r2']:+.3f}</td><td class=\"num\">{t['models'][0]['cov90']:.3f}</td></tr>"
            for t in leaderboard.get("tasks", [])
        )
        lb_html = (
            f'<h2>Real-data zero-shot OOD leaderboard ({len(leaderboard.get("tasks", []))} tasks)</h2>'
            f'<table><thead><tr><th>model</th><th>mean rmse</th><th>mean r2</th><th>mean 90% cov</th><th>tasks</th></tr></thead><tbody>{s_rows}</tbody></table>'
            f'<h3>Task winners</h3><table><thead><tr><th>task</th><th>train &rarr; test</th><th>winner</th><th>rmse</th><th>r2</th><th>90% cov</th></tr></thead><tbody>{t_rows}</tbody></table>'
        )

    disc_html = "<p>Run with <code>--include-discover</code> to populate.</p>"
    if discoveries:
        disc_html = '<h2>AutoLaw discovered equations</h2>' + "".join(
            f'<section class="card"><div class="card-head"><h3>{html.escape(d["name"])}</h3><span class="small mono">holdout: {html.escape(d["holdout"])}</span></div>'
            f'<p class="mono small">{html.escape(d["best"]["expression"])}</p>'
            f'<table><thead><tr><th>terms</th><th>equation</th><th>worst env rmse</th><th>holdout rmse</th><th>holdout r2</th></tr></thead><tbody>'
            + "".join(
                f'<tr><td class="num">{p["complexity"]}</td><td class="mono small">{html.escape(p["expression"])}</td>'
                f'<td class="num">{p["worst_env_rmse"]:.4f}</td><td class="num">{p.get("holdout_rmse", "n/a")}</td><td class="num">{p.get("holdout_r2", "n/a")}</td></tr>'
                for p in d.get("pareto", [])
            )
            + '</tbody></table></section>'
            for d in discoveries
        )

    bench_html = "<p>Run with <code>--include-bench</code> to populate.</p>"
    if bench:
        b_rows = "".join(
            f"<tr><td>{html.escape(r['model'])}</td><td class=\"num\">{r['mean_holdout_rmse']:.4f}</td>"
            f"<td class=\"num\">{r['mean_holdout_r2']:+.4f}</td><td class=\"num\">{r['mean_parent_f1']:.3f}</td></tr>"
            for r in bench.get("summary", [])
        )
        w_rows = []
        for w in bench.get("worlds", []):
            nl_txt = f" (nl: {w['nonlinear_icp_estimate']})" if w.get("nonlinear_icp_estimate") is not None else ""
            w_rows.append(
                f"<tr><td>{html.escape(w['world'])}</td><td>{html.escape(w['true_verdict'])}</td><td>{html.escape(w['audit_verdict'])}</td>"
                f"<td class=\"num\">{w['autonomy_score']:.2f}</td><td>{html.escape(str(w['icp_status']))}</td>"
                f"<td class=\"mono small\">{html.escape(str(w['icp_estimate']) + nl_txt)}</td></tr>"
            )
        w_rows_html = "".join(w_rows)
        bench_html = (
            f'<h2>Synthetic benchmark ({len(bench.get("worlds", []))} worlds)</h2>'
            f'<table><thead><tr><th>model</th><th>mean ood rmse</th><th>mean ood r2</th><th>mean parent f1</th></tr></thead><tbody>{b_rows}</tbody></table>'
            f'<h3>Per-world audit</h3><table><thead><tr><th>world</th><th>expected</th><th>audit</th><th>score</th><th>icp status</th><th>icp set</th></tr></thead><tbody>{w_rows_html}</tbody></table>'
        )

    cf_section_html = (
        '<h2>Counterfactual shock comparison (gamma=5, 90% conformal)</h2>'
        '<div class="sim-box"><label>Law <select id="simLaw"></select></label> '
        '<label>Shock <input id="simShock" type="range" min="-10" max="10" step="0.5" value="2"> <span id="simShockVal" class="mono">2</span></label>'
        '<div id="simOut" class="mono small" style="margin-top:8px;"></div></div>'
        f'<table><thead><tr><th>law</th><th>shock</th><th>ols delta</th><th>anchor delta</th><th>anchor 90% interval</th><th>sign flip</th></tr></thead><tbody>{"".join(cf_rows_html)}</tbody></table>'
    ) if cf_rows_html else "<p>No shock definitions found.</p>"

    cases_html = "<p>Run with <code>--include-cases</code> to populate.</p>"
    if cases:
        es = cases.get("it_did_event_study", {})
        cs = cases.get("it_did_callaway_santanna", {})
        si = cases.get("synth_india_fit", {})
        gm = cases.get("granger_india_monthly") or {}
        pc = cases.get("pc_global_skeleton") or {}
        g_rows = "".join(
            f'<tr><td class="mono small">{html.escape(e["cause"])} &rarr; {html.escape(e["effect"])}</td>'
            f'<td class="num">{e["lag"]}</td><td class="num">{e["f_stat"]:.2f}</td><td class="num">{e["pvalue"]:.5f}</td></tr>'
            for e in gm.get("edges", [])
        )
        p_rows = "".join(
            f'<tr><td class="mono small">{html.escape(e["a"])} &mdash; {html.escape(e["b"])}</td>'
            f'<td class="num">{e["env_freq"]:.2f}</td><td>{"yes" if e["invariant"] else "no"}</td></tr>'
            for e in pc.get("edges", [])
        )
        c_rows = "".join(
            f'<tr><td class="mono small">{html.escape(c["name"])}</td><td class="num">{c["stat"]:+.3f}</td>'
            f'<td class="num">{c["pvalue_approx"]:.3f}</td><td>{"yes" if c["cointegrated_5pct"] else "no"}</td>'
            f'<td>{"I(0)" if c["y_stationary"] else "I(1)"} / {"I(0)" if c["x_stationary"] else "I(1)"}</td></tr>'
            for c in cases.get("cointegration", [])
        )
        w_str = ", ".join(f"{k}: {v:.2f}" for k, v in list(si.get("weights", {}).items())[:6])
        cases_html = (
            '<h2>Policy case studies, causal graphs, and cointegration</h2>'
            '<section class="card">'
            '<h3>Inflation targeting adoption (32 IMF adopters, staggered DID)</h3>'
            f'<p class="small mono">n={es.get("n_obs", 0)} | units={es.get("n_entities", 0)} | pre-trend p={es.get("pretrend_pvalue", "n/a")} | CS ATT={cs.get("overall_att")} (se={cs.get("overall_se")}, p={cs.get("overall_pvalue")})</p>'
            f'<div class="svg-wrap">{_svg_event_study(es)}</div>'
            '<p class="small">Significant pre-treatment leads reflect disinflation before adoption (consistent with Ball &amp; Sheridan 2005 mean reversion).</p>'
            '</section>'
            '<section class="card">'
            '<h3>Synthetic control: India 2015 Flexible Inflation Targeting</h3>'
            f'<p class="small mono">donors={si.get("n_donors")} | pre RMSPE={si.get("pre_rmspe")} | post gap={si.get("post_mean_gap")} pp | placebo p={si.get("placebo_pvalue")} | weights: {html.escape(w_str)}</p>'
            f'<div class="svg-wrap">{_svg_synth_control(si)}</div>'
            '</section>'
            '<h3>India monthly Granger-causality network (2013-2025)</h3>'
            f'<table><thead><tr><th>direction</th><th>lag</th><th>F</th><th>p</th></tr></thead><tbody>{g_rows}</tbody></table>'
            '<h3>Global invariant PC skeleton (Fisher-z across eras)</h3>'
            f'<table><thead><tr><th>edge</th><th>env freq</th><th>invariant</th></tr></thead><tbody>{p_rows}</tbody></table>'
            '<h3>Engle-Granger cointegration audit</h3>'
            f'<table><thead><tr><th>pair</th><th>stat</th><th>approx p</th><th>coint (5%)</th><th>y / x</th></tr></thead><tbody>{c_rows}</tbody></table>'
        )

    ds_opts = "".join(f'<option value="{html.escape(d)}">{html.escape(d)}</option>' for d in datasets)
    v_opts = "".join(f'<option value="{html.escape(v)}">{html.escape(v)}</option>' for v in verdicts)
    counts = {v: sum(1 for a in audits if a["verdict"] == v) for v in verdicts}
    stat_pills = " ".join(f'<span class="tag tag-{html.escape(v)}">{html.escape(v)}: {n}</span>' for v, n in counts.items())
    payload_json = json.dumps(
        {"audits": audits, "bench": bench, "leaderboard": leaderboard, "discoveries": discoveries, "diagnostics": diagnostics, "cases": cases},
        default=_json_default,
    ).replace("</", "<\\/")

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{html.escape(title)}</title>
<style>
  :root {{ --bg:#fafaf7; --panel:#ffffff; --ink:#1a1a18; --muted:#5c5c55; --border:#dfdfd8; --head:#f2f2ec; --track:#e6e6e2; --accent:#1f4f78; }}
  body.dark {{ --bg:#121417; --panel:#1a1d21; --ink:#e8e8e3; --muted:#a2a6ab; --border:#2e333a; --head:#22262b; --track:#30353d; --accent:#6ca6d8; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--ink); font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; }}
  main {{ max-width:1120px; margin:0 auto; padding:24px 18px 64px; }}
  .topbar {{ display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; }}
  h1 {{ font-size:26px; margin:0; letter-spacing:-0.02em; }}
  h2 {{ font-size:17px; margin:20px 0 10px; border-bottom:1px solid var(--border); padding-bottom:6px; }}
  h3 {{ font-size:15px; margin:0; }}
  p {{ margin:6px 0 12px; color:var(--muted); }}
  a {{ color:var(--accent); text-decoration:none; }}
  a:hover {{ text-decoration:underline; }}
  .btn {{ padding:5px 10px; border:1px solid var(--border); border-radius:4px; background:var(--panel); color:var(--ink); cursor:pointer; font-size:12px; }}
  .tabs {{ display:flex; flex-wrap:wrap; gap:6px; border-bottom:1px solid var(--border); margin:16px 0 18px; padding-bottom:8px; }}
  .tab {{ padding:6px 11px; border:1px solid var(--border); border-radius:4px; background:var(--panel); cursor:pointer; font-size:12.5px; color:var(--ink); }}
  .tab.active {{ background:var(--ink); color:var(--bg); border-color:var(--ink); }}
  .panel {{ display:none; }}
  .panel.active {{ display:block; }}
  .controls {{ display:flex; flex-wrap:wrap; gap:8px; margin:10px 0 12px; align-items:center; }}
  input, select {{ padding:5px 8px; border:1px solid var(--border); border-radius:4px; background:var(--panel); color:var(--ink); font-size:13px; }}
  .sim-box {{ background:var(--panel); border:1px solid var(--border); border-radius:6px; padding:12px 14px; margin-bottom:14px; }}
  table {{ width:100%; border-collapse:collapse; background:var(--panel); border:1px solid var(--border); margin:8px 0 16px; }}
  th, td {{ padding:6px 8px; border-bottom:1px solid var(--border); text-align:left; font-size:12.5px; }}
  th {{ font-weight:600; background:var(--head); cursor:pointer; user-select:none; }}
  .num {{ text-align:right; font-variant-numeric:tabular-nums; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; }}
  .mono {{ font-family:ui-monospace,SFMono-Regular,Menlo,monospace; }}
  .small {{ font-size:12px; }}
  .card {{ background:var(--panel); border:1px solid var(--border); border-radius:6px; padding:14px 16px; margin:14px 0; }}
  .card-head {{ display:flex; justify-content:space-between; align-items:center; gap:12px; flex-wrap:wrap; }}
  .svg-wrap {{ overflow-x:auto; margin:6px 0 10px; }}
  .tag {{ display:inline-block; padding:2px 7px; border-radius:3px; font-size:11px; font-weight:600; text-transform:uppercase; letter-spacing:0.03em; }}
  .tag-invariant {{ background:#e3f2ec; color:#1b5e46; }}
  .tag-conditional {{ background:#f6ecd4; color:#7a5200; }}
  .tag-fragile {{ background:#f9e4e2; color:#8c2020; }}
  .tag-spurious {{ background:#f1d8da; color:#73111a; }}
  .tag-unidentified {{ background:#e9e9e5; color:#474742; }}
  .meta-bar {{ display:flex; flex-wrap:wrap; gap:6px; margin:8px 0 4px; }}
  code {{ background:var(--head); padding:1px 4px; border-radius:3px; font-size:12px; }}
</style>
</head>
<body>
<main>
  <div class="topbar">
    <h1>constance</h1>
    <div style="display:flex;gap:6px;">
      <button class="btn" id="dlCsv">Export CSV</button>
      <button class="btn" id="dlJson">Export JSON</button>
      <button class="btn" id="themeBtn">Theme</button>
    </div>
  </div>
  <p>Cross-environment invariance audits across {len(datasets)} official keyless panels (World Bank, BIS, US BEA, Eurostat, MoSPI eSankhyiki, NASA POWER, Our World in Data).</p>
  <div class="meta-bar">{stat_pills}</div>

  <div class="tabs">
    <button class="tab active" data-tab="laws">Laws ({len(audits)})</button>
    <button class="tab" data-tab="irf">Local Projections</button>
    <button class="tab" data-tab="quantile">Quantile Tails</button>
    <button class="tab" data-tab="speccurve">Spec Curves</button>
    <button class="tab" data-tab="breaks">Breaks &amp; FDR</button>
    <button class="tab" data-tab="cases">Case Studies</button>
    <button class="tab" data-tab="leaderboard">OOD Leaderboard</button>
    <button class="tab" data-tab="discover">AutoLaw</button>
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
      <thead><tr><th data-sort="law">law</th><th data-sort="dataset">dataset</th><th data-sort="verdict">verdict</th><th data-sort="score">score</th><th data-sort="n">n</th><th data-sort="loeo">loeo r2</th><th>het p</th><th>sup-wald break</th><th>icp</th></tr></thead>
      <tbody>{''.join(rows_html)}</tbody>
    </table>
    <h2>Breakdown by environment</h2>
    {''.join(details_html)}
  </div>
  <div class="panel" id="tab-irf">{irf_html}</div>
  <div class="panel" id="tab-quantile">{q_html}</div>
  <div class="panel" id="tab-speccurve">{sc_html}</div>
  <div class="panel" id="tab-breaks">{bp_html}</div>
  <div class="panel" id="tab-cases">{cases_html}</div>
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

  document.getElementById('themeBtn').addEventListener('click', () => document.body.classList.toggle('dark'));
  document.getElementById('dlJson').addEventListener('click', () => {{
    const blob = new Blob([JSON.stringify(window.__CONSTANCE_DATA__, null, 2)], {{type:'application/json'}});
    const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = 'constance_results.json'; a.click();
  }});
  document.getElementById('dlCsv').addEventListener('click', () => {{
    const hdr = ['law','dataset','verdict','autonomy_score','n_obs','loeo_r2_mean','heterogeneity_p'];
    const lines = [hdr.join(',')];
    (window.__CONSTANCE_DATA__.audits || []).forEach(a => lines.push([a.name, a.dataset||'', a.verdict, a.autonomy_score, a.n_obs, a.loeo_r2_mean, a.heterogeneity_p].join(',')));
    const blob = new Blob([lines.join('\\n')], {{type:'text/csv'}});
    const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = 'constance_laws.csv'; a.click();
  }});

  const q = document.getElementById('qLaw'), fd = document.getElementById('fDataset'), fv = document.getElementById('fVerdict');
  const rows = Array.from(document.querySelectorAll('#lawTable tbody tr'));
  const cards = Array.from(document.querySelectorAll('.law-card'));
  function applyFilters() {{
    const s = q.value.trim().toLowerCase(), d = fd.value, v = fv.value;
    rows.forEach(r => r.style.display = ((!s || r.dataset.law.includes(s)) && (!d || r.dataset.dataset === d) && (!v || r.dataset.verdict === v)) ? '' : 'none');
    cards.forEach(c => c.style.display = ((!s || c.dataset.law.includes(s)) && (!d || c.dataset.dataset === d) && (!v || c.dataset.verdict === v)) ? '' : 'none');
  }}
  [q, fd, fv].forEach(el => el.addEventListener('input', applyFilters));

  document.querySelectorAll('#lawTable th[data-sort]').forEach(th => {{
    let dir = -1;
    th.addEventListener('click', () => {{
      const k = th.dataset.sort; dir = -dir;
      const tbody = document.querySelector('#lawTable tbody');
      rows.sort((a, b) => {{
        const va = a.dataset[k], vb = b.dataset[k], na = Number(va), nb = Number(vb);
        return (!Number.isNaN(na) && !Number.isNaN(nb)) ? (na - nb) * dir : String(va).localeCompare(String(vb)) * dir;
      }}).forEach(r => tbody.appendChild(r));
    }});
  }});

  const audits = (window.__CONSTANCE_DATA__.audits || []).filter(a => a.counterfactual);
  const sel = document.getElementById('simLaw'), rng = document.getElementById('simShock'), lbl = document.getElementById('simShockVal'), out = document.getElementById('simOut');
  if (sel && audits.length) {{
    audits.forEach((a, i) => {{
      const opt = document.createElement('option'); opt.value = i;
      opt.textContent = a.name + ' (' + Object.keys(a.counterfactual.shocks)[0] + ')';
      sel.appendChild(opt);
    }});
    function updateSim() {{
      const cf = audits[Number(sel.value)].counterfactual;
      const k = Object.keys(cf.shocks)[0], d = Number(rng.value);
      lbl.textContent = (d >= 0 ? '+' : '') + d.toFixed(1) + ' on ' + k;
      const olsD = cf.pooled_ols.coef[k] * d, arD = cf.anchor.coef[k] * d;
      const flip = (Math.abs(olsD) > 1e-9 && Math.abs(arD) > 1e-9 && Math.sign(olsD) !== Math.sign(arD));
      out.textContent = 'pooled_ols delta: ' + olsD.toFixed(4) + '  |  anchor(gamma=5) delta: ' + arD.toFixed(4) + (flip ? '  |  SIGN FLIP' : '');
    }}
    sel.addEventListener('change', updateSim); rng.addEventListener('input', updateSim); updateSim();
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
    diagnostics: dict[str, Any] | None = None,
    cases: dict[str, Any] | None = None,
) -> Path:
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(
        render_atlas_html(
            audits, bench=bench, leaderboard=leaderboard, discoveries=discoveries, diagnostics=diagnostics, cases=cases
        ),
        encoding="utf-8",
    )
    return dest
