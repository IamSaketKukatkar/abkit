"""The ``abkit`` command line.

Exit codes: 0 success, 1 a --fail-on gate was triggered, 2 usage or input
error, 130 interrupted with Ctrl-C.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time

from abkit import (
    __version__,
    decision,
    events,
    experiment,
    guardrails,
    html,
    metrics,
    power,
    report,
)
from abkit import simulate as sim
from abkit.events import InputError
from abkit.stats import StatsError

EXIT_OK, EXIT_GATE, EXIT_USAGE, EXIT_INTERRUPT = 0, 1, 2, 130


# --------------------------------------------------------------------------
# Argument types: every number is checked before any work starts
# --------------------------------------------------------------------------


def _number(text: str, name: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{name} must be a number, got {text!r}") from None
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError(f"{name} must be a finite number")
    return value


def open_unit(name: str):
    def parse(text: str) -> float:
        value = _number(text, name)
        if not 0.0 < value < 1.0:
            raise argparse.ArgumentTypeError(f"{name} must be between 0 and 1 (exclusive)")
        return value

    return parse


def positive_float(name: str):
    def parse(text: str) -> float:
        value = _number(text, name)
        if value <= 0.0:
            raise argparse.ArgumentTypeError(f"{name} must be greater than 0")
        return value

    return parse


def nonzero_float(name: str):
    def parse(text: str) -> float:
        value = _number(text, name)
        if value == 0.0:
            raise argparse.ArgumentTypeError(f"{name} must not be 0")
        return value

    return parse


def int_range(name: str, low: int, high: int):
    def parse(text: str) -> int:
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(
                f"{name} must be a whole number, got {text!r}"
            ) from None
        if not low <= value <= high:
            raise argparse.ArgumentTypeError(f"{name} must be between {low} and {high}")
        return value

    return parse


def winsor_pct(text: str) -> float:
    value = _number(text, "--winsorize")
    if not 50.0 <= value < 100.0:
        raise argparse.ArgumentTypeError("--winsorize must be at least 50 and below 100 (e.g. 99)")
    return value


def split_arg(text: str) -> tuple[float, float]:
    parts = text.replace("/", ":").split(":")
    try:
        a, b = (float(p) for p in parts)
    except ValueError:
        raise argparse.ArgumentTypeError("--split must look like 50:50 or 90:10") from None
    if not (a > 0 and b > 0 and math.isfinite(a) and math.isfinite(b)):
        raise argparse.ArgumentTypeError("--split needs two positive numbers, e.g. 50:50")
    return a, b


def ratio_arg(text: str) -> tuple[str, str]:
    num, sep, den = text.partition("/")
    if not sep or not num.strip() or not den.strip():
        raise argparse.ArgumentTypeError("--ratio must look like NUMERATOR_EVENT/DENOMINATOR_EVENT")
    return num.strip(), den.strip()


def guardrail_arg(text: str) -> tuple[str, str]:
    name, sep, direction = text.rpartition(":")
    if not sep:
        return text.strip(), "down"
    if direction not in ("up", "down") or not name.strip():
        raise argparse.ArgumentTypeError(
            "--guardrail must look like EVENT, EVENT:down (bad if it falls) or EVENT:up"
        )
    return name.strip(), direction


def fail_on_arg(text: str) -> list[str]:
    names = [t.strip() for t in text.split(",") if t.strip()]
    bad = [n for n in names if n not in decision.FAIL_ON_CHOICES]
    if bad or not names:
        raise argparse.ArgumentTypeError(
            f"--fail-on accepts: {', '.join(decision.FAIL_ON_CHOICES)} (comma separated)"
        )
    return names


def steps_arg(text: str) -> list[str]:
    steps = [s.strip() for s in text.split(",") if s.strip()]
    if not 2 <= len(steps) <= 10:
        raise argparse.ArgumentTypeError(
            "--steps needs between 2 and 10 event names, comma separated"
        )
    return steps


# --------------------------------------------------------------------------
# Output helpers
# --------------------------------------------------------------------------


def write_output(path: str, text: str) -> None:
    """Write a report file atomically; ``-`` prints to standard output."""
    if path == "-":
        sys.stdout.write(text)
        return
    folder = os.path.dirname(os.path.abspath(path))
    if os.path.isdir(path):
        raise InputError(f"{path} is a folder; give a file name")
    if not os.path.isdir(folder):
        raise InputError(f"folder not found: {folder}")
    try:
        fd, tmp = tempfile.mkstemp(dir=folder, prefix=".abkit-", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(text)
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
    except OSError as exc:
        raise InputError(f"could not write {path}: {exc.strerror or exc}") from None


def emit_json(obj) -> None:
    sys.stdout.write(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def _columns(args) -> dict[str, str | None]:
    return {
        "user_id": args.user_col,
        "ts": args.time_col,
        "event": args.event_col,
        "variant": args.variant_col,
        "value": args.value_col,
        "segment": args.segment_col,
    }


def _open(args):
    return events.open_log(args.log, _columns(args), max_rows=args.max_rows)


def _window(conn, args) -> tuple[int, int]:
    lo, hi = events.time_range(conn)
    start = events.parse_date_arg(args.start) if args.start else lo
    end = events.parse_date_arg(args.end) if args.end else hi + 1
    if start >= end:
        raise InputError("--start must be before --end")
    return start, end


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------


def _check_event_names(conn, args) -> None:
    """A misspelt event name would silently read as a 0% metric; refuse it instead."""
    wanted = list(args.conversion or []) + list(args.revenue or []) + list(args.count or [])
    for num, den in args.ratio or []:
        wanted += [num, den]
    wanted += [name for name, _ in args.guardrail or []]
    missing = sorted(
        {
            name
            for name in wanted
            if conn.execute("SELECT 1 FROM events WHERE event = ? LIMIT 1", (name,)).fetchone()
            is None
        }
    )
    if missing:
        known = [
            row[0]
            for row in conn.execute("SELECT DISTINCT event FROM events ORDER BY event LIMIT 21")
        ]
        shown = ", ".join(known[:20]) + (", ..." if len(known) > 20 else "")
        names = ", ".join(repr(m) for m in missing)
        raise InputError(f"no event named {names} in the log; events found: {shown}")


def cmd_analyze(args) -> int:
    if not (args.conversion or args.revenue or args.count or args.ratio):
        raise InputError("name at least one metric: --conversion, --revenue, --count or --ratio")
    conn, info = _open(args)
    _check_event_names(conn, args)
    cfg = experiment.Config(
        conversions=args.conversion,
        revenues=args.revenue,
        counts=args.count,
        ratios=args.ratio,
        guardrail_events=args.guardrail,
        control=args.control,
        treatment=args.treatment,
        start=events.parse_date_arg(args.start) if args.start else None,
        end=events.parse_date_arg(args.end) if args.end else None,
        alpha=args.alpha,
        power=args.power,
        mde=args.mde,
        baseline=args.baseline,
        split=args.split,
        cuped=args.cuped,
        pre_days=args.pre_days,
        winsorize=args.winsorize,
        bootstrap=args.bootstrap,
        seed=args.seed,
        segments=args.segments,
        srm_threshold=args.srm_threshold,
        no_time=args.no_time,
    )
    result = experiment.analyze(conn, info, cfg)
    verdict = decision.decide(result)
    failed = decision.gate_failures(result, verdict, args.fail_on)
    full = {
        "tool": "abkit",
        "version": __version__,
        "decision": verdict,
        "gate_failed": failed,
    } | result
    if args.markdown:
        write_output(args.markdown, report.experiment_markdown(result, verdict))
    if args.html:
        write_output(args.html, html.experiment_html(result, verdict, args.title))
    if args.json:
        emit_json(full)
    elif "-" not in (args.markdown, args.html):
        sys.stdout.write(report.experiment_text(result, verdict))
        if failed:
            sys.stdout.write(f"\nGate failed (--fail-on): {', '.join(failed)}\n")
    return EXIT_GATE if failed else EXIT_OK


def cmd_plan(args) -> int:
    plan = power.plan_experiment(
        args.baseline,
        args.mde,
        sd=args.sd,
        power=args.power,
        alpha=args.alpha,
        ratio=args.split[1] / args.split[0],
        daily_users=args.daily_users,
    )
    if args.json:
        emit_json(plan.to_dict())
        return EXIT_OK
    what = "conversion rate" if plan.kind == "conversion" else "average"
    after = plan.baseline + plan.mde_absolute
    shown = (lambda v: decision.pct(v, 2)) if plan.kind == "conversion" else decision.num
    lines = [
        f"To detect a {decision.pct(abs(plan.mde_relative), 1)} relative change in a {what} "
        f"of {shown(plan.baseline)} (to {shown(after)}),",
        f"with {decision.pct(plan.power, 0)} power at alpha = {plan.alpha:g} (two-sided):",
        "",
        f"  control:   {plan.n_control:,} users",
        f"  treatment: {plan.n_treatment:,} users",
        f"  total:     {plan.n_total:,} users",
    ]
    if plan.days is not None:
        lines += [
            "",
            f"At {plan.daily_users:,.0f} new users a day that is {plan.days} day(s).",
            f"Run whole weeks so every weekday is counted equally: {plan.weeks_rounded_days} days.",
        ]
    lines += [
        "",
        "Halving the effect you want to detect needs about four times the users.",
    ]
    print("\n".join(lines))
    return EXIT_OK


def cmd_srm(args) -> int:
    ratios = None
    if args.split:
        ratios = [float(x) for x in args.split.replace("/", ":").split(":")]
    res = guardrails.srm_check(args.counts, ratios, args.threshold)
    if args.json:
        emit_json(res.to_dict())
    else:
        rows = [
            [
                f"group {i + 1}",
                f"{o:,}",
                f"{e:,.1f}",
                decision.pct(o / sum(res.observed), 2),
                decision.pct(r, 2),
            ]
            for i, (o, e, r) in enumerate(zip(res.observed, res.expected, res.ratios, strict=True))
        ]
        print(
            report.table(["Group", "Observed", "Expected", "Observed share", "Planned share"], rows)
        )
        print(f"\nchi-square = {res.chi2:.4f}, df = {res.df}, p = {decision.pval(res.p_value)}")
        message = {
            "ok": "OK: the split is consistent with the plan.",
            "watch": f"WATCH: unusual (p < {guardrails.SRM_WATCH:g}) but above the alarm level "
            f"(p < {res.threshold:g}). Check how users are assigned and logged.",
            "fail": f"FAIL: sample ratio mismatch (p < {res.threshold:g}). Do not trust the "
            "experiment's metrics until the cause is found.",
        }[res.status]
        print(message)
    return EXIT_GATE if (res.status == "fail" and args.fail) else EXIT_OK


def cmd_funnel(args) -> int:
    if args.show_sql:
        print(metrics.funnel_sql(len(args.steps)))
        return EXIT_OK
    conn, _ = _open(args)
    start, end = _window(conn, args)
    window = int(args.window_hours * 3600) if args.window_hours else None
    steps = metrics.funnel(conn, args.steps, start, end, window)
    if args.json:
        emit_json({"steps": [s.to_dict() for s in steps], "window_seconds": window})
    else:
        print(report.funnel_text(steps, args.markdown_table))
        if steps[0].users == 0:
            print(f"\nNo '{steps[0].event}' events were found in the date range.")
    return EXIT_OK


def cmd_retention(args) -> int:
    if args.show_sql:
        print(metrics.retention_sql(bool(args.cohort_event), bool(args.return_event)))
        return EXIT_OK
    conn, _ = _open(args)
    start, end = _window(conn, args)
    tbl = metrics.retention(
        conn, start, end, args.period, args.periods, args.cohort_event, args.return_event
    )
    if args.json:
        emit_json(tbl.to_dict())
    else:
        print(report.retention_text(tbl, args.markdown_table))
        print("\nBlank cells are not zero: that cohort is too young for the data to know yet.")
    return EXIT_OK


def cmd_active(args) -> int:
    if args.show_sql:
        print(metrics.ACTIVE_USERS_SQL)
        return EXIT_OK
    conn, _ = _open(args)
    start, end = _window(conn, args)
    au = metrics.active_users(conn, start, end, args.mau_days)
    if args.json:
        emit_json(au.to_dict())
    else:
        print(report.active_text(au, args.markdown_table, args.last))
    return EXIT_OK


def cmd_tree(args) -> int:
    if args.show_sql:
        print(metrics.TREE_SQL)
        return EXIT_OK
    conn, _ = _open(args)
    start, end = _window(conn, args)
    tree = metrics.metric_tree(conn, args.event, start, end)
    change = None
    if args.compare_halves:
        mid = start + (end - start) // 2
        change = metrics.tree_change(
            metrics.metric_tree(conn, args.event, start, mid),
            metrics.metric_tree(conn, args.event, mid, end),
        )
    if args.json:
        emit_json(tree.to_dict() | {"change": change})
    else:
        print(report.tree_text(tree, change))
    return EXIT_OK


def cmd_load(args) -> int:
    events.check_sqlite_version()
    if os.path.isdir(args.db):
        raise InputError(f"{args.db} is a folder; give a file name for the database")
    if os.path.exists(args.db) and not args.append:
        raise InputError(f"{args.db} already exists; delete it or pass --append")
    t0 = time.perf_counter()
    conn = events.new_database(args.db)
    try:
        info = events.load_csv(conn, args.log, _columns(args), max_rows=args.max_rows)
        events.create_indexes(conn)
    finally:
        conn.close()
    took = time.perf_counter() - t0
    if args.json:
        emit_json(info.to_dict() | {"db": args.db, "seconds": took})
    else:
        print(
            f"Loaded {info.rows:,} events into {args.db} in {took:.1f} s"
            + (f" ({info.bad_rows:,} unreadable rows skipped)." if info.bad_rows else ".")
        )
    return EXIT_OK


def cmd_simulate(args) -> int:
    cfg = sim.SimConfig(
        users=args.users,
        days=args.days,
        pre_days=args.pre_days,
        base_rate=args.base_rate,
        lift=args.lift,
        treatment_share=args.treatment_share,
        lose_treatment=args.lose_treatment,
        novelty=args.novelty,
        start=args.start,
        seed=args.seed,
    )
    count = sim.write_csv(cfg, args.out)
    if args.out != "-":
        print(f"Wrote {count:,} synthetic events for {cfg.users:,} users to {args.out}")
    return EXIT_OK


# --------------------------------------------------------------------------
# Parser
# --------------------------------------------------------------------------


def _add_log_args(p: argparse.ArgumentParser, window: bool = True) -> None:
    p.add_argument("log", help="event log: a CSV file or a SQLite file made by 'abkit load'")
    g = p.add_argument_group("columns (CSV only; common header names are detected)")
    g.add_argument("--user-col", metavar="NAME")
    g.add_argument("--time-col", metavar="NAME")
    g.add_argument("--event-col", metavar="NAME")
    g.add_argument("--variant-col", metavar="NAME")
    g.add_argument("--value-col", metavar="NAME")
    g.add_argument("--segment-col", metavar="NAME")
    p.add_argument(
        "--max-rows",
        type=int_range("--max-rows", 1, 10**10),
        default=None,
        help="refuse CSV files with more rows than this",
    )
    if window:
        p.add_argument("--start", metavar="DATE", help="first moment to include (UTC)")
        p.add_argument("--end", metavar="DATE", help="first moment to exclude (UTC)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="abkit",
        description="A/B test analysis and product metrics from a raw event log.",
    )
    parser.add_argument("--version", action="version", version=f"abkit {__version__}")
    sub = parser.add_subparsers(dest="command", required=True, metavar="command")

    a = sub.add_parser("analyze", help="analyse an A/B test and recommend a decision")
    _add_log_args(a)
    a.add_argument(
        "--conversion",
        action="append",
        default=[],
        metavar="EVENT",
        help="share of users who did EVENT at least once (repeatable)",
    )
    a.add_argument(
        "--revenue",
        action="append",
        default=[],
        metavar="EVENT",
        help="sum of EVENT's value per user (repeatable)",
    )
    a.add_argument(
        "--count",
        action="append",
        default=[],
        metavar="EVENT",
        help="number of EVENT events per user (repeatable)",
    )
    a.add_argument(
        "--ratio",
        action="append",
        default=[],
        type=ratio_arg,
        metavar="NUM/DEN",
        help="count of NUM events divided by count of DEN events (delta method)",
    )
    a.add_argument(
        "--guardrail",
        action="append",
        default=[],
        type=guardrail_arg,
        metavar="EVENT[:up|:down]",
        help="a metric that must not get worse; :down (default) means a fall is bad",
    )
    a.add_argument("--control", metavar="NAME")
    a.add_argument("--treatment", metavar="NAME")
    a.add_argument(
        "--split",
        type=split_arg,
        default=(1.0, 1.0),
        metavar="C:T",
        help="planned control:treatment split (default 50:50)",
    )
    a.add_argument("--alpha", type=open_unit("--alpha"), default=0.05)
    a.add_argument("--power", type=open_unit("--power"), default=0.8)
    a.add_argument(
        "--mde",
        type=nonzero_float("--mde"),
        default=0.05,
        help="smallest relative change worth detecting (default 0.05 = 5%%)",
    )
    a.add_argument(
        "--baseline",
        type=positive_float("--baseline"),
        default=None,
        help="planning value of the primary metric in control (default: measured)",
    )
    a.add_argument("--cuped", action="store_true", help="reduce variance with pre-period data")
    a.add_argument(
        "--pre-days",
        type=int_range("--pre-days", 1, 3650),
        default=None,
        help="days before --start to use for CUPED (default: everything earlier)",
    )
    a.add_argument(
        "--winsorize",
        type=winsor_pct,
        default=None,
        metavar="PCT",
        help="cap per-user values at this percentile, e.g. 99",
    )
    a.add_argument(
        "--bootstrap",
        type=int_range("--bootstrap", 0, 100000),
        default=2000,
        help="bootstrap resamples for value metrics (0 turns it off)",
    )
    a.add_argument("--seed", type=int_range("--seed", 0, 2**31 - 1), default=0)
    a.add_argument(
        "--segments",
        action="store_true",
        help="break the primary metric down by the segment column",
    )
    a.add_argument(
        "--srm-threshold", type=open_unit("--srm-threshold"), default=guardrails.SRM_THRESHOLD
    )
    a.add_argument(
        "--no-time",
        action="store_true",
        help="the log has no real timestamps: skip the day-by-day checks",
    )
    a.add_argument(
        "--fail-on",
        type=fail_on_arg,
        default=[],
        metavar="LIST",
        help="exit 1 if any of these is true: " + ", ".join(decision.FAIL_ON_CHOICES),
    )
    a.add_argument("--json", action="store_true", help="print the full result as JSON")
    a.add_argument("--markdown", metavar="FILE", help="also write a Markdown report ('-' = stdout)")
    a.add_argument("--html", metavar="FILE", help="also write an HTML report ('-' = stdout)")
    a.add_argument("--title", default="A/B test report")
    a.set_defaults(func=cmd_analyze)

    p = sub.add_parser("plan", help="sample size and duration for a planned experiment")
    p.add_argument(
        "--baseline",
        type=positive_float("--baseline"),
        required=True,
        help="control conversion rate (e.g. 0.10), or control average with --sd",
    )
    p.add_argument(
        "--mde",
        type=nonzero_float("--mde"),
        required=True,
        help="relative change to detect (0.05 = 5%%)",
    )
    p.add_argument(
        "--sd",
        type=positive_float("--sd"),
        default=None,
        help="per-user standard deviation (for an average instead of a rate)",
    )
    p.add_argument(
        "--daily-users",
        type=positive_float("--daily-users"),
        default=None,
        help="new users entering the experiment per day, both groups together",
    )
    p.add_argument("--alpha", type=open_unit("--alpha"), default=0.05)
    p.add_argument("--power", type=open_unit("--power"), default=0.8)
    p.add_argument("--split", type=split_arg, default=(1.0, 1.0), metavar="C:T")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_plan)

    s = sub.add_parser("srm", help="sample ratio mismatch check from group sizes")
    s.add_argument("counts", nargs="+", type=int_range("a group size", 0, 10**12))
    s.add_argument("--split", metavar="A:B[:C]", help="planned split (default equal)")
    s.add_argument("--threshold", type=open_unit("--threshold"), default=guardrails.SRM_THRESHOLD)
    s.add_argument("--fail", action="store_true", help="exit 1 on a mismatch")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_srm)

    f = sub.add_parser("funnel", help="users reaching each step, drop-off and time to convert")
    _add_log_args(f)
    f.add_argument("--steps", type=steps_arg, required=True, metavar="A,B,C")
    f.add_argument(
        "--window-hours",
        type=positive_float("--window-hours"),
        default=None,
        help="all steps must happen within this many hours of step 1",
    )
    f.set_defaults(func=cmd_funnel)

    r = sub.add_parser("retention", help="cohort retention table")
    _add_log_args(r)
    r.add_argument("--period", choices=("day", "week"), default="day")
    r.add_argument("--periods", type=int_range("--periods", 1, 365), default=7)
    r.add_argument(
        "--cohort-event", metavar="EVENT", help="event that starts a cohort (default: any)"
    )
    r.add_argument("--return-event", metavar="EVENT", help="event that counts as coming back")
    r.set_defaults(func=cmd_retention)

    d = sub.add_parser("active", help="DAU, WAU, MAU and stickiness")
    _add_log_args(d)
    d.add_argument("--mau-days", type=int_range("--mau-days", 7, 90), default=28)
    d.add_argument(
        "--last",
        type=int_range("--last", 1, 3660),
        default=14,
        help="how many of the most recent days to print",
    )
    d.set_defaults(func=cmd_active)

    t = sub.add_parser("tree", help="north-star metric tree")
    _add_log_args(t)
    t.add_argument("--event", required=True, help="the event the north star counts (e.g. purchase)")
    t.add_argument(
        "--compare-halves",
        action="store_true",
        help="explain the change between the first and second half of the range",
    )
    t.set_defaults(func=cmd_tree)

    for q in (f, r, d, t):
        q.add_argument("--json", action="store_true")
        q.add_argument("--show-sql", action="store_true", help="print the SQL and exit")
        q.add_argument("--markdown-table", action="store_true", help="print tables as Markdown")

    ld = sub.add_parser("load", help="convert a CSV event log to an indexed SQLite file")
    _add_log_args(ld, window=False)
    ld.add_argument("--db", required=True, metavar="FILE")
    ld.add_argument("--append", action="store_true", help="add to an existing database")
    ld.add_argument("--json", action="store_true")
    ld.set_defaults(func=cmd_load)

    g = sub.add_parser("simulate", help="write a synthetic event log with a known true effect")
    g.add_argument("--out", required=True, metavar="FILE", help="CSV to write ('-' = stdout)")
    g.add_argument("--users", type=int_range("--users", 2, 50_000_000), default=20000)
    g.add_argument("--days", type=int_range("--days", 1, 365), default=14)
    g.add_argument("--pre-days", type=int_range("--pre-days", 0, 365), default=14)
    g.add_argument("--base-rate", type=open_unit("--base-rate"), default=0.10)
    g.add_argument("--lift", type=float, default=0.0, help="true relative lift, e.g. 0.1")
    g.add_argument("--treatment-share", type=open_unit("--treatment-share"), default=0.5)
    g.add_argument(
        "--lose-treatment",
        type=float,
        default=0.0,
        help="share of treatment users silently dropped (creates an SRM)",
    )
    g.add_argument(
        "--novelty",
        type=float,
        default=0.0,
        help="extra lift on the first day that fades to zero by the last",
    )
    g.add_argument("--start", default="2026-03-02", metavar="YYYY-MM-DD")
    g.add_argument("--seed", type=int_range("--seed", 0, 2**31 - 1), default=0)
    g.set_defaults(func=cmd_simulate)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (InputError, StatsError) as exc:
        print(f"abkit: error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except KeyboardInterrupt:
        print("abkit: interrupted", file=sys.stderr)
        return EXIT_INTERRUPT
    except BrokenPipeError:
        # The reader of our output went away (for example `abkit ... | head`).
        try:
            sys.stdout.close()
        except OSError:
            pass
        return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
