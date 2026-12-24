"""Plain-text and Markdown output."""

from __future__ import annotations

import textwrap

from abkit import __version__
from abkit.decision import metric_value, num, pct, pval
from abkit.events import format_day


def table(headers: list[str], rows: list[list[str]], markdown: bool = False) -> str:
    """A simple aligned table (terminal) or a Markdown table."""
    cells = [[str(c) for c in r] for r in rows]
    if markdown:
        esc = [[c.replace("|", "\\|") for c in r] for r in [headers] + cells]
        lines = ["| " + " | ".join(esc[0]) + " |", "|" + "---|" * len(headers)]
        lines += ["| " + " | ".join(r) + " |" for r in esc[1:]]
        return "\n".join(lines)
    widths = [len(h) for h in headers]
    for r in cells:
        for i, c in enumerate(r):
            widths[i] = max(widths[i], len(c))
    out = ["  ".join(h.ljust(w) for h, w in zip(headers, widths, strict=True)).rstrip()]
    out.append("  ".join("-" * w for w in widths))
    out += ["  ".join(c.ljust(w) for c, w in zip(r, widths, strict=True)).rstrip() for r in cells]
    return "\n".join(out)


def _wrap(text: str, indent: str = "    ") -> str:
    return textwrap.fill(
        text, width=88, initial_indent=indent[:-2] + "- ", subsequent_indent=indent
    )


def seconds(s: float | None) -> str:
    if s is None:
        return "n/a"
    if s < 90:
        return f"{s:.0f} s"
    if s < 5400:
        return f"{s / 60:.1f} min"
    if s < 172800:
        return f"{s / 3600:.1f} h"
    return f"{s / 86400:.1f} d"


# --------------------------------------------------------------------------
# Experiment report
# --------------------------------------------------------------------------


def checks_rows(result: dict) -> list[list[str]]:
    srm, plan, seq = result["srm"], result["plan"], result["sequential"]
    nov, seg = result.get("novelty"), result.get("segments")
    rows = [
        [
            "Sample ratio (SRM)",
            {"ok": "OK", "watch": "WATCH", "fail": "FAIL"}[srm["status"]],
            f"{srm['observed'][0]:,} vs {srm['observed'][1]:,} users; planned "
            f"{pct(srm['ratios'][0], 0)}/{pct(srm['ratios'][1], 0)}; p = {pval(srm['p_value'])}",
        ]
    ]
    if plan.get("required_control"):
        rows.append(
            [
                "Planned sample size",
                "REACHED" if plan["reached"] else pct(plan["progress"], 0),
                f"{plan['n_control']:,} of {plan['required_control']:,} users per group for a "
                f"{pct(abs(plan['mde_relative']), 1)} effect; detectable now: "
                f"{pct(plan.get('achieved_mde_relative'), 1)}",
            ]
        )
    if seq:
        first = seq["first_significant_day"]
        rows.append(
            [
                "Peeking-safe p-value",
                pval(seq["p_always_valid"]),
                f"ordinary p = {pval(result['metrics'][0]['result']['p_value'])}; "
                + (f"crossed on {format_day(first)}" if first is not None else "not crossed"),
            ]
        )
    if nov:
        if nov["status"] == "not_enough_days":
            rows.append(["Novelty / primacy", "SKIPPED", "needs at least 7 full days"])
        else:
            rows.append(
                [
                    "Novelty / primacy",
                    nov["status"].upper(),
                    f"daily lift {pct(nov['first_half_lift'], 1, True)} first half, "
                    f"{pct(nov['second_half_lift'], 1, True)} second half; trend p = "
                    f"{pval(nov['p_value'])}",
                ]
            )
    if seg and seg.get("simpson"):
        s = seg["simpson"]
        flag = "WARNING" if (s["reversal"] or s["mix_shift"]) else "OK"
        rows.append(
            [
                "Simpson's paradox",
                flag,
                f"overall difference {num(s['pooled_diff'])}, re-weighted by segment "
                f"{num(s['stratified_diff'])}; {s['segments_up']} segment(s) up, "
                f"{s['segments_down']} down",
            ]
        )
    return rows


def metrics_rows(result: dict) -> list[list[str]]:
    rows = []
    for m in result["metrics"]:
        f = m["final"]
        adj = m.get("p_adjusted")
        ci = (
            f"{pct(f['lift_ci_low'], 1, True)} to {pct(f['lift_ci_high'], 1, True)}"
            if f["lift"] is not None
            else "n/a"
        )
        rows.append(
            [
                m["label"],
                m["role"],
                metric_value(m["kind"], f["mean_a"]),
                metric_value(m["kind"], f["mean_b"]),
                pct(f["lift"], 1, True),
                ci,
                pval(f["p_value"]),
                pval(adj["benjamini_hochberg"]) if adj else "-",
                f["method"],
            ]
        )
    return rows


METRIC_HEADERS = [
    "Metric", "Role", "Control", "Treatment", "Lift", "95% interval", "p", "p (BH)", "Method"
]  # fmt: skip


def segment_rows(result: dict) -> list[list[str]]:
    kind = result["metrics"][0]["kind"]
    rows = []
    for r in result["segments"]["rows"]:
        if "result" not in r:
            rows.append(
                [r["segment"], f"{r['n_control']:,}", f"{r['n_treatment']:,}"] + ["n/a"] * 5
            )
            continue
        res = r["result"]
        rows.append(
            [
                r["segment"],
                f"{r['n_control']:,}",
                f"{r['n_treatment']:,}",
                metric_value(kind, res["mean_a"]),
                metric_value(kind, res["mean_b"]),
                pct(res["lift"], 1, True),
                pval(res["p_value"]),
                pval(r["p_adjusted"]["benjamini_hochberg"]),
            ]
        )
    return rows


SEGMENT_HEADERS = [
    "Segment",
    "Control n",
    "Treatment n",
    "Control",
    "Treatment",
    "Lift",
    "p",
    "p (BH)",
]


def extra_lines(result: dict) -> list[str]:
    """Bootstrap, CUPED and winsorising details, one line each."""
    out = []
    for m in result["metrics"]:
        b = m.get("bootstrap")
        if b and b["lift"] is not None and b["lift_ci_low"] is not None:
            out.append(
                f"{m['label']}: bootstrap 95% interval for the lift "
                f"{pct(b['lift_ci_low'], 1, True)} to {pct(b['lift_ci_high'], 1, True)} "
                f"({b['method']})."
            )
        c = m.get("cuped")
        if c:
            out.append(
                f"{m['label']}: CUPED removed {pct(c['variance_reduction'], 1)} of the variance "
                f"(correlation with the {c['covariate']}: {c['correlation']:.2f})."
            )
    return out


def window_line(inp: dict) -> str:
    if inp["days"] is None:
        return "Window: the log has no usable timestamps (--no-time)"
    return f"Window: {inp['window_start']} to {inp['window_end']} UTC ({inp['days']:.1f} days)"


def experiment_text(result: dict, decision: dict) -> str:
    inp = result["input"]
    lines = [
        f"abkit {__version__}  A/B test report",
        f"Input: {inp['source']} ({inp['rows']:,} events"
        + (f", {inp['bad_rows']:,} unreadable rows skipped)" if inp["bad_rows"] else ")"),
        window_line(inp),
        f"Groups: control = {inp['control']} ({inp['users_control']:,} users), "
        f"treatment = {inp['treatment']} ({inp['users_treatment']:,} users)",
        "",
        f"DECISION: {decision['headline']}",
        "",
        "  Why:",
    ]
    lines += [_wrap(r) for r in decision["reasons"]]
    if decision["caveats"]:
        lines += ["", "  Caveats:"] + [_wrap(c) for c in decision["caveats"]]
    lines += ["", "Checks", table(["Check", "Status", "Detail"], checks_rows(result))]
    lines += ["", "Metrics", table(METRIC_HEADERS, metrics_rows(result))]
    extra = extra_lines(result)
    if extra:
        lines += [""] + [_wrap(e, "  ") for e in extra]
    if result.get("segments"):
        lines += [
            "",
            "Segments (primary metric; p-values corrected for the number of segments)",
            table(SEGMENT_HEADERS, segment_rows(result)),
        ]
    return "\n".join(lines) + "\n"


def experiment_markdown(result: dict, decision: dict) -> str:
    inp = result["input"]
    lines = [
        "# A/B test report",
        "",
        f"**Decision: {decision['headline']}**",
        "",
        f"- Input: `{inp['source']}` ({inp['rows']:,} events)",
        f"- {window_line(inp)}",
        f"- Control: `{inp['control']}` ({inp['users_control']:,} users). "
        f"Treatment: `{inp['treatment']}` ({inp['users_treatment']:,} users)",
        "",
        "## Why",
        "",
    ]
    lines += [f"- {r}" for r in decision["reasons"]]
    if decision["caveats"]:
        lines += ["", "## Caveats", ""] + [f"- {c}" for c in decision["caveats"]]
    lines += ["", "## Checks", "", table(["Check", "Status", "Detail"], checks_rows(result), True)]
    lines += ["", "## Metrics", "", table(METRIC_HEADERS, metrics_rows(result), True)]
    extra = extra_lines(result)
    if extra:
        lines += [""] + [f"- {e}" for e in extra]
    if result.get("segments"):
        lines += ["", "## Segments", "", table(SEGMENT_HEADERS, segment_rows(result), True)]
    lines += ["", f"_Generated by abkit {__version__}._"]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# Product metrics
# --------------------------------------------------------------------------


def funnel_text(steps, markdown: bool = False) -> str:
    rows = [
        [
            str(s.step),
            s.event,
            f"{s.users:,}",
            pct(s.share_of_first, 2),
            pct(s.share_of_previous, 2),
            pct(s.drop_off, 2) if s.step > 1 else "-",
            seconds(s.median_seconds_from_first) if s.step > 1 else "-",
        ]
        for s in steps
    ]
    headers = [
        "Step",
        "Event",
        "Users",
        "Of step 1",
        "Of previous",
        "Drop-off",
        "Median time from step 1",
    ]
    return table(headers, rows, markdown)


def retention_text(tbl, markdown: bool = False) -> str:
    label = "Day" if tbl.period == "day" else "Week"
    width = max((len(r) for r in tbl.counts), default=0)
    headers = ["Cohort", "Users"] + [f"{label} {n}" for n in range(width)]
    scale = 1 if tbl.period == "day" else 7
    shift = 0 if tbl.period == "day" else -3

    def name(cohort: int) -> str:
        return format_day(cohort * scale + shift)

    rows = []
    for cohort, size, rates in zip(tbl.cohorts, tbl.sizes, tbl.rates(), strict=True):
        rows.append([name(cohort), f"{size:,}"] + ["" if r is None else pct(r, 1) for r in rates])
    avg = tbl.average()
    rows.append(
        ["All cohorts", f"{sum(tbl.sizes):,}"] + ["" if r is None else pct(r, 1) for r in avg]
    )
    return table(headers, rows, markdown)


def active_text(au, markdown: bool = False, last: int = 14) -> str:
    rows = [
        [format_day(d.day), f"{d.dau:,}", f"{d.wau:,}", f"{d.mau:,}", pct(d.stickiness, 1)]
        for d in au.days[-last:]
    ]
    headers = ["Day", "DAU", "WAU (7 d)", f"MAU ({au.mau_days} d)", "DAU/MAU"]
    summary = (
        f"Average DAU {au.avg_dau:,.0f}, WAU {au.avg_wau:,.0f}, MAU {au.avg_mau:,.0f}; "
        f"stickiness (DAU/MAU) {pct(au.stickiness, 1)} over days with a full "
        f"{au.mau_days}-day window."
    )
    return summary + "\n\n" + table(headers, rows, markdown)


def _node(node) -> str:
    if node.unit == "share":
        return pct(node.value, 2)
    if node.unit == "count":
        return f"{node.value:,.0f}"
    return f"{node.value:,.2f}"


def tree_text(tree, change: list[dict] | None = None) -> str:
    lines = [f"{tree.north_star.name}: {_node(tree.north_star)}"]
    for i, f in enumerate(tree.factors):
        joint = "`-- " if i == len(tree.factors) - 1 else "|-- "
        sign = "  " if i == 0 else "x "
        lines.append(f"  {joint}{sign}{f.name}: {_node(f)}")
    if change:
        lines += ["", "Change between the two halves of the range:"]
        rows = [
            [
                c["name"],
                pct(c["before"], 2) if c["unit"] == "share" else num(c["before"]),
                pct(c["after"], 2) if c["unit"] == "share" else num(c["after"]),
                pct(c["change"], 1, True),
                pct(c["share_of_change"], 0) if c["share_of_change"] is not None else "n/a",
            ]
            for c in change
        ]
        lines.append(
            table(["Factor", "First half", "Second half", "Change", "Share of the move"], rows)
        )
    return "\n".join(lines)
