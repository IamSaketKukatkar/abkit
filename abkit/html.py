"""A self-contained HTML report.

Safety rules followed here:

* every piece of text that comes from the data goes through ``html.escape``;
* there is no JavaScript and nothing is loaded from the network;
* a Content-Security-Policy meta tag forbids everything except the one inline
  style sheet, which is allowed by its SHA-256 hash (so even an injected
  ``<style>`` or ``style=`` attribute would be ignored by the browser);
* charts are inline SVG drawn with plain attributes, never ``style=``.
"""

from __future__ import annotations

import base64
import hashlib
import math
from html import escape

from abkit import __version__, report
from abkit.decision import pct, pval
from abkit.events import format_day

BLUE = "#257de0"  # series 1
ORANGE = "#f47230"  # series 2
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

CSS = """
*{box-sizing:border-box}
body{margin:0;background:#f9f9f9;color:#191919;font:15px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:980px;margin:0 auto;padding:20px 16px 48px}
h1{font-size:22px;margin:0 0 4px}
h2{font-size:17px;margin:28px 0 8px}
p{margin:6px 0}
p,li,h1,h2{overflow-wrap:anywhere}
.meta{color:#666}
.card{background:#fff;border:1px solid #e7e7e7;border-radius:10px;padding:16px;margin:14px 0}
.verdict{font-size:24px;font-weight:700;margin:0 0 6px}
.tag{display:inline-block;font-size:12px;font-weight:700;letter-spacing:.04em;padding:2px 8px;border-radius:999px;border:1px solid #c2c2c2;color:#191919;background:#f2f2f2;margin-bottom:8px}
.tag.ship{border-color:#0aac23}
.tag.do_not_ship,.tag.invalid{border-color:#dc3c3d}
.tag.keep_running{border-color:#fbb315}
ul{margin:6px 0 6px 20px;padding:0}
li{margin:4px 0}
.tw{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:14px}
td,th{overflow-wrap:anywhere;text-align:left;padding:6px 10px;border-bottom:1px solid #e7e7e7;vertical-align:top}
th{color:#666;font-weight:600;white-space:nowrap}
td.n{font-variant-numeric:tabular-nums;white-space:nowrap}
table.wide{min-width:760px}
.card h2{margin-top:0}
svg{display:block;width:100%;height:auto}
.legend{color:#666;font-size:13px;margin:4px 0 0}
.sw{display:inline-block;width:14px;height:3px;border-radius:2px;vertical-align:middle;margin:0 6px 2px 0}
.sw.b{background:#257de0}
.sw.o{background:#f47230;margin-left:14px}
footer{color:#666;font-size:13px;margin-top:24px}
"""


def csp() -> str:
    digest = base64.b64encode(hashlib.sha256(CSS.encode("utf-8")).digest()).decode("ascii")
    return (
        f"default-src 'none'; style-src 'sha256-{digest}'; img-src data:; "
        "base-uri 'none'; form-action 'none'"
    )


def _table(
    headers: list[str], rows: list[list[str]], numeric_from: int = 1, numeric_to: int = 99
) -> str:
    head = "".join(f"<th>{escape(h)}</th>" for h in headers)
    body = []
    for r in rows:
        cells = "".join(
            f'<td class="n">{escape(str(c))}</td>'
            if numeric_from <= i < numeric_to
            else f"<td>{escape(str(c))}</td>"
            for i, c in enumerate(r)
        )
        body.append(f"<tr>{cells}</tr>")
    wide = ' class="wide"' if len(headers) > 5 else ""
    return f'<div class="tw"><table{wide}><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def _f(x: float) -> str:
    return f"{x:.1f}"


def _nice_step(span: float, target: int = 5) -> float:
    if span <= 0:
        return 1.0
    raw = span / target
    mag = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 5, 10):
        if raw <= m * mag:
            return m * mag
    return 10 * mag


def forest_svg(metrics: list[dict]) -> str:
    """Relative lift with its 95% interval, one row per metric."""
    rows = [m for m in metrics if m["final"]["lift"] is not None]
    if not rows:
        return ""
    lo = min(min(m["final"]["lift_ci_low"], 0.0) for m in rows)
    hi = max(max(m["final"]["lift_ci_high"], 0.0) for m in rows)
    pad = (hi - lo) * 0.08 or 0.01
    lo, hi = lo - pad, hi + pad
    w, left, right, top, row_h = 720, 250, 70, 14, 34
    h = top + row_h * len(rows) + 34
    plot_w = w - left - right

    def x(v: float) -> float:
        return left + (v - lo) / (hi - lo) * plot_w

    step = _nice_step(hi - lo)
    out = [
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Relative lift with 95% interval for each metric">'
    ]
    tick = math.ceil(lo / step) * step
    while tick <= hi + 1e-12:
        out.append(
            f'<line x1="{_f(x(tick))}" y1="{top}" x2="{_f(x(tick))}" y2="{h - 30}" stroke="{GRID}" stroke-width="1"/>'
            f'<text x="{_f(x(tick))}" y="{h - 12}" font-size="12" fill="{INK2}" text-anchor="middle">{escape(pct(tick, 1 if step < 0.01 else 0, True))}</text>'
        )
        tick += step
    out.append(
        f'<line x1="{_f(x(0))}" y1="{top}" x2="{_f(x(0))}" y2="{h - 30}" stroke="{AXIS}" stroke-width="1.5"/>'
    )
    for i, m in enumerate(rows):
        f = m["final"]
        y = top + row_h * i + row_h / 2
        tip = (
            f"{m['label']}: {pct(f['lift'], 2, True)} "
            f"({pct(f['lift_ci_low'], 2, True)} to {pct(f['lift_ci_high'], 2, True)}), p = {pval(f['p_value'])}"
        )
        label = m["label"] if len(m["label"]) <= 34 else m["label"][:33] + "…"
        out.append(
            f"<g><title>{escape(tip)}</title>"
            f'<text x="{left - 12}" y="{_f(y + 4)}" font-size="13" fill="{INK}" text-anchor="end">{escape(label)}</text>'
            f'<line x1="{_f(x(f["lift_ci_low"]))}" y1="{_f(y)}" x2="{_f(x(f["lift_ci_high"]))}" y2="{_f(y)}" stroke="{BLUE}" stroke-width="2" stroke-linecap="round"/>'
            f'<circle cx="{_f(x(f["lift"]))}" cy="{_f(y)}" r="5" fill="{BLUE}" stroke="#ffffff" stroke-width="2"/>'
            f'<text x="{w - right + 8}" y="{_f(y + 4)}" font-size="12" fill="{INK2}">{escape(pct(f["lift"], 1, True))}</text>'
            "</g>"
        )
    out.append("</svg>")
    return "".join(out)


def _line(points: list[tuple[float, float]], color: str) -> str:
    if not points:
        return ""
    d = "M" + " L".join(f"{_f(px)},{_f(py)}" for px, py in points)
    return f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>'


def pvalue_svg(daily: list[dict], alpha: float) -> str:
    """Ordinary and always-valid p-value at the end of each day (log scale)."""
    days = [d for d in daily if d["naive_p"] is not None]
    if len(days) < 2:
        return ""
    floor = 1e-4
    w, h, left, right, top, bottom = 720, 260, 56, 150, 14, 34
    pw, ph = w - left - right, h - top - bottom

    def x(i: int) -> float:
        return left + i / (len(days) - 1) * pw

    def y(p: float) -> float:
        p = min(1.0, max(p, floor))
        return top + (math.log10(p) / math.log10(floor)) * ph

    out = [
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="p-value at the end of each day, ordinary and always-valid">'
    ]
    for p in (1.0, 0.1, 0.01, 0.001, 0.0001):
        out.append(
            f'<line x1="{left}" y1="{_f(y(p))}" x2="{left + pw}" y2="{_f(y(p))}" stroke="{GRID}" stroke-width="1"/>'
            f'<text x="{left - 8}" y="{_f(y(p) + 4)}" font-size="12" fill="{INK2}" text-anchor="end">{p:g}</text>'
        )
    out.append(
        f'<line x1="{left}" y1="{_f(y(alpha))}" x2="{left + pw}" y2="{_f(y(alpha))}" stroke="{INK2}" stroke-width="1" stroke-dasharray="4 4"/>'
        f'<text x="{left + 6}" y="{_f(y(alpha) - 5)}" font-size="12" fill="{INK2}">alpha = {alpha:g}</text>'
    )
    every = max(1, len(days) // 7)
    for i, d in enumerate(days):
        if i % every == 0 or i == len(days) - 1:
            out.append(
                f'<text x="{_f(x(i))}" y="{h - 12}" font-size="12" fill="{INK2}" text-anchor="middle">{escape(format_day(d["day"])[5:])}</text>'
            )
    naive = [(x(i), y(d["naive_p"])) for i, d in enumerate(days)]
    valid = [(x(i), y(d["always_valid_p"])) for i, d in enumerate(days)]
    out.append(_line(naive, BLUE) + _line(valid, ORANGE))
    for i, d in enumerate(days):
        tip = (
            f"{format_day(d['day'])}: ordinary p = {pval(d['naive_p'])}, "
            f"always-valid p = {pval(d['always_valid_p'])}"
        )
        out.append(
            f"<g><title>{escape(tip)}</title>"
            f'<circle cx="{_f(naive[i][0])}" cy="{_f(naive[i][1])}" r="4" fill="{BLUE}" stroke="#ffffff" stroke-width="2"/>'
            f'<circle cx="{_f(valid[i][0])}" cy="{_f(valid[i][1])}" r="4" fill="{ORANGE}" stroke="#ffffff" stroke-width="2"/>'
            "</g>"
        )
    ny, vy = naive[-1][1], valid[-1][1]
    if abs(ny - vy) < 14:  # keep the two end labels from overlapping
        ny, vy = (ny - 7, vy + 7) if ny <= vy else (ny + 7, vy - 7)
    out.append(
        f'<text x="{left + pw + 10}" y="{_f(ny + 4)}" font-size="12" fill="{INK}">Ordinary p</text>'
        f'<text x="{left + pw + 10}" y="{_f(vy + 4)}" font-size="12" fill="{INK}">Always-valid p</text>'
    )
    out.append("</svg>")
    return "".join(out)


def lift_svg(daily: list[dict]) -> str:
    """Cumulative relative lift at the end of each day."""
    days = [d for d in daily if d["cumulative_lift"] is not None]
    if len(days) < 2:
        return ""
    values = [d["cumulative_lift"] for d in days]
    lo, hi = min(values + [0.0]), max(values + [0.0])
    pad = (hi - lo) * 0.1 or 0.01
    lo, hi = lo - pad, hi + pad
    w, h, left, right, top, bottom = 720, 220, 56, 150, 14, 34
    pw, ph = w - left - right, h - top - bottom

    def x(i: int) -> float:
        return left + i / (len(days) - 1) * pw

    def y(v: float) -> float:
        return top + (hi - v) / (hi - lo) * ph

    out = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Cumulative relative lift by day">']
    step = _nice_step(hi - lo, 4)
    tick = math.ceil(lo / step) * step
    while tick <= hi + 1e-12:
        out.append(
            f'<line x1="{left}" y1="{_f(y(tick))}" x2="{left + pw}" y2="{_f(y(tick))}" stroke="{GRID}" stroke-width="1"/>'
            f'<text x="{left - 8}" y="{_f(y(tick) + 4)}" font-size="12" fill="{INK2}" text-anchor="end">{escape(pct(tick, 1 if step < 0.01 else 0, True))}</text>'
        )
        tick += step
    out.append(
        f'<line x1="{left}" y1="{_f(y(0))}" x2="{left + pw}" y2="{_f(y(0))}" stroke="{AXIS}" stroke-width="1.5"/>'
    )
    every = max(1, len(days) // 7)
    for i, d in enumerate(days):
        if i % every == 0 or i == len(days) - 1:
            out.append(
                f'<text x="{_f(x(i))}" y="{h - 12}" font-size="12" fill="{INK2}" text-anchor="middle">{escape(format_day(d["day"])[5:])}</text>'
            )
    pts = [(x(i), y(v)) for i, v in enumerate(values)]
    out.append(_line(pts, BLUE))
    for (px, py), d in zip(pts, days, strict=True):
        tip = f"{format_day(d['day'])}: lift so far {pct(d['cumulative_lift'], 2, True)} ({d['n_control'] + d['n_treatment']:,} users)"
        out.append(
            f'<g><title>{escape(tip)}</title><circle cx="{_f(px)}" cy="{_f(py)}" r="4" fill="{BLUE}" stroke="#ffffff" stroke-width="2"/></g>'
        )
    out.append(
        f'<text x="{left + pw + 10}" y="{_f(pts[-1][1] + 4)}" font-size="12" fill="{INK}">{escape(pct(values[-1], 1, True))} so far</text>'
    )
    out.append("</svg>")
    return "".join(out)


def experiment_html(result: dict, decision: dict, title: str = "A/B test report") -> str:
    inp = result["input"]
    alpha = result["settings"]["alpha"]
    parts = [
        "<!doctype html>",
        '<html lang="en"><head><meta charset="utf-8">',
        f'<meta http-equiv="Content-Security-Policy" content="{escape(csp(), quote=True)}">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        '<meta name="referrer" content="no-referrer">',
        f"<title>{escape(title)}</title>",
        f"<style>{CSS}</style></head><body><main>",
        f"<h1>{escape(title)}</h1>",
        f'<p class="meta">{escape(str(inp["source"]))} · {inp["rows"]:,} events · '
        f"{escape(report.window_line(inp))}</p>",
        f'<p class="meta">Control: {escape(str(inp["control"]))} ({inp["users_control"]:,} users) · '
        f"Treatment: {escape(str(inp['treatment']))} ({inp['users_treatment']:,} users)</p>",
        '<div class="card">',
        f'<span class="tag {escape(decision["verdict"])}">DECISION</span>',
        f'<p class="verdict">{escape(decision["headline"])}</p>',
        "<ul>" + "".join(f"<li>{escape(r)}</li>" for r in decision["reasons"]) + "</ul>",
        "</div>",
    ]
    if decision["caveats"]:
        parts.append(
            '<div class="card"><h2>Caveats</h2><ul>'
            + "".join(f"<li>{escape(c)}</li>" for c in decision["caveats"])
            + "</ul></div>"
        )
    parts.append("<h2>Checks</h2>")
    parts.append(_table(["Check", "Status", "Detail"], report.checks_rows(result), 1, 2))
    parts.append("<h2>Metrics</h2>")
    forest = forest_svg(result["metrics"])
    if forest:
        parts.append(
            '<div class="card"><p class="meta">Relative lift of treatment over control. '
            "The line is the 95% interval; if it crosses zero the difference is not reliable.</p>"
            f"{forest}</div>"
        )
    parts.append(_table(report.METRIC_HEADERS, report.metrics_rows(result), 1, 8))
    extra = report.extra_lines(result)
    if extra:
        parts.append("<ul>" + "".join(f"<li>{escape(e)}</li>" for e in extra) + "</ul>")
    pchart = pvalue_svg(result["daily"], alpha)
    if pchart:
        parts.append("<h2>Day by day</h2>")
        parts.append(
            '<div class="card"><p class="meta">p-value at the end of each day (log scale). '
            "The ordinary p-value wobbles under the line by luck; stopping the first time it "
            "does is the peeking mistake. The always-valid p-value only moves down and is "
            "safe to act on at any time.</p>"
            f'{pchart}<p class="legend"><span class="sw b"></span>Ordinary p-value'
            '<span class="sw o"></span>Always-valid p-value (mSPRT)</p></div>'
        )
        lchart = lift_svg(result["daily"])
        if lchart:
            parts.append(
                '<div class="card"><p class="meta">Relative lift on the primary metric, '
                f"all users so far, at the end of each day.</p>{lchart}</div>"
            )
        rows = [
            [
                format_day(d["day"]),
                f"{d['n_control']:,}",
                f"{d['n_treatment']:,}",
                pct(d["cumulative_lift"], 2, True),
                pval(d["naive_p"]),
                pval(d["always_valid_p"]),
            ]
            for d in result["daily"]
        ]
        parts.append(
            _table(
                [
                    "Day",
                    "Control users",
                    "Treatment users",
                    "Lift so far",
                    "Ordinary p",
                    "Always-valid p",
                ],
                rows,
            )
        )
    if result.get("segments"):
        parts.append("<h2>Segments</h2>")
        parts.append(_table(report.SEGMENT_HEADERS, report.segment_rows(result)))
    parts.append(
        f"<footer>Generated by abkit {escape(__version__)}. No scripts, no network requests.</footer>"
    )
    parts.append("</main></body></html>")
    return "\n".join(parts) + "\n"
