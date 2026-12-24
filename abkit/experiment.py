"""Analyse an A/B test from the event log.

The flow, in order:

1. Find the experiment window and the two groups.
2. Give every user one group and one "first seen" time (their exposure).
   Users who show up in both groups are set aside and counted.
3. Check the split (sample ratio mismatch) before looking at any metric.
4. For each metric build one number per user, then compare the groups.
5. Rebuild what the test looked like at the end of each day, to get the
   always-valid (peeking-safe) p-value and the day-by-day trend.
6. Work out how big a sample the experiment needed and how far along it is.

Everything is returned as one plain dictionary; :mod:`abkit.decision` turns
that into a recommendation and :mod:`abkit.report` prints it.
"""

from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass, field

from abkit import guardrails, power, sequential, stats
from abkit.events import DAY, InputError, LoadInfo, format_ts

ASSIGN_SQL = """CREATE TEMP TABLE assigned AS
SELECT user_id,
       MIN(variant)            AS variant,
       COUNT(DISTINCT variant) AS n_variants,
       MIN(ts)                 AS first_ts
FROM events
WHERE variant IN (:control, :treatment) AND ts >= :start AND ts < :end
GROUP BY user_id"""

# One row per user per day for one event, counted from the user's exposure.
EVENT_SQL = """SELECT a.user_id, e.ts / 86400 AS day, COUNT(*) AS n, SUM(e.value) AS total
FROM assigned AS a
JOIN events AS e
  ON e.user_id = a.user_id AND e.event = :event AND e.ts >= a.first_ts AND e.ts < :end
WHERE a.n_variants = 1
GROUP BY a.user_id, day"""

PRE_SQL = """SELECT a.user_id,
       COUNT(*)                                          AS all_events,
       SUM(CASE WHEN e.event = :event THEN 1 ELSE 0 END) AS n,
       SUM(CASE WHEN e.event = :event THEN e.value END)  AS total
FROM assigned AS a
JOIN events AS e
  ON e.user_id = a.user_id AND e.ts >= :pre_start AND e.ts < :start
WHERE a.n_variants = 1
GROUP BY a.user_id"""

SEGMENT_SQL = """SELECT user_id, segment, MIN(ts)
FROM events
WHERE segment IS NOT NULL AND segment <> '' AND ts >= :start AND ts < :end
GROUP BY user_id"""

CONTROL_NAMES = ("control", "ctrl", "a", "baseline", "base", "holdout", "old", "original")
MAX_SEGMENTS = 12


@dataclass
class Config:
    conversions: list[str] = field(default_factory=list)
    revenues: list[str] = field(default_factory=list)
    counts: list[str] = field(default_factory=list)
    ratios: list[tuple[str, str]] = field(default_factory=list)
    guardrail_events: list[tuple[str, str]] = field(default_factory=list)  # (event, down|up)
    control: str | None = None
    treatment: str | None = None
    start: int | None = None
    end: int | None = None
    alpha: float = 0.05
    power: float = 0.8
    mde: float = 0.05  # relative
    baseline: float | None = None
    split: tuple[float, float] = (1.0, 1.0)  # planned control : treatment
    cuped: bool = False
    pre_days: int | None = None
    winsorize: float | None = None
    bootstrap: int = 2000
    seed: int = 0
    segments: bool = False
    srm_threshold: float = guardrails.SRM_THRESHOLD
    # True when the log has no real timestamps (a per-user table turned into
    # events): every check that needs days is skipped instead of guessed.
    no_time: bool = False


def _clean(obj):
    """Make a structure JSON-safe: NaN and infinity become None."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_clean(v) for v in obj]
    return obj


def _pick_groups(conn, cfg: Config, start: int, end: int) -> tuple[str, str, dict[str, int]]:
    rows = conn.execute(
        "SELECT variant, COUNT(DISTINCT user_id) FROM events "
        "WHERE variant IS NOT NULL AND variant <> '' AND ts >= ? AND ts < ? GROUP BY variant",
        (start, end),
    ).fetchall()
    counts = {str(v): int(n) for v, n in rows}
    names = sorted(counts)
    if len(names) < 2:
        found = f"only {names[0]!r}" if names else "none"
        raise InputError(f"need two experiment groups in the variant column, found {found}")
    for label, given in (("--control", cfg.control), ("--treatment", cfg.treatment)):
        if given is not None and given not in counts:
            raise InputError(
                f"{label} {given!r} is not in the data; groups found: {', '.join(names)}"
            )
    control, treatment = cfg.control, cfg.treatment
    if control is None and treatment is None:
        if len(names) > 2:
            raise InputError(
                f"found {len(names)} groups ({', '.join(names)}); choose two with "
                "--control and --treatment"
            )
        control = next((n for n in names if n.lower() in CONTROL_NAMES), names[0])
        treatment = next(n for n in names if n != control)
    elif control is None or treatment is None:
        others = [n for n in names if n not in (control, treatment)]
        if len(others) != 1:
            raise InputError(
                "give both --control and --treatment when there are more than two groups"
            )
        control = control or others[0]
        treatment = treatment or others[0]
    if control == treatment:
        raise InputError("--control and --treatment must be different groups")
    return control, treatment, counts


class _Users:
    """One slot per analysed user: group, exposure day, and metric columns."""

    def __init__(self, rows):
        self.index: dict[str, int] = {}
        self.arm: list[int] = []
        self.first_day: list[int] = []
        for user_id, arm, first_ts in rows:
            self.index[user_id] = len(self.arm)
            self.arm.append(arm)
            self.first_day.append(first_ts // DAY)
        self.n = len(self.arm)
        self.idx_a = [i for i, a in enumerate(self.arm) if a == 0]
        self.idx_b = [i for i, a in enumerate(self.arm) if a == 1]

    def split(self, column: list[float]) -> tuple[list[float], list[float]]:
        return [column[i] for i in self.idx_a], [column[i] for i in self.idx_b]


class _EventData:
    """Per-user totals for one event, plus the per-day rows behind them."""

    def __init__(self, conn, users: _Users, event: str, end: int):
        self.count = [0.0] * users.n
        self.total = [0.0] * users.n
        self.daily: list[tuple[int, int, float, float]] = []  # day, user, count, total
        self.has_values = False
        for user_id, day, n, total in conn.execute(EVENT_SQL, {"event": event, "end": end}):
            i = users.index.get(user_id)
            if i is None:
                continue
            value = float(total) if total is not None else 0.0
            if total is not None:
                self.has_values = True
            self.count[i] += n
            self.total[i] += value
            self.daily.append((day, i, float(n), value))
        self.daily.sort()
        self.rows = len(self.daily)


def _daily_looks(users: _Users, data: _EventData, kind: str, first_day: int, last_day: int):
    """What the primary metric looked like at the end of each day.

    Returns one :class:`sequential.Look` per day, built from running sums, and
    the day's own relative lift (for the novelty check)."""
    arrivals = [[0, 0] for _ in range(last_day - first_day + 1)]
    for arm, day in zip(users.arm, users.first_day, strict=True):
        if first_day <= day <= last_day:
            arrivals[day - first_day][arm] += 1
    running = [0.0] * users.n if kind != "conversion" else None
    seen = [False] * users.n
    n = [0, 0]
    s = [0.0, 0.0]
    ss = [0.0, 0.0]
    looks, lifts = [], []
    pos = 0
    daily = data.daily
    for d in range(first_day, last_day + 1):
        n[0] += arrivals[d - first_day][0]
        n[1] += arrivals[d - first_day][1]
        day_sum = [0.0, 0.0]
        while pos < len(daily) and daily[pos][0] <= d:
            _, i, cnt, total = daily[pos]
            pos += 1
            arm = users.arm[i]
            if kind == "count":
                total = cnt
            if kind != "conversion":
                old = running[i]
                running[i] = old + total
                s[arm] += total
                ss[arm] += running[i] ** 2 - old**2
                day_sum[arm] += total
            else:
                day_sum[arm] += 1.0  # active converters today
                if not seen[i]:
                    seen[i] = True
                    s[arm] += 1.0
                    ss[arm] += 1.0
        looks.append(sequential.moments_look(n[0], s[0], ss[0], n[1], s[1], ss[1]))
        rate_a = day_sum[0] / n[0] if n[0] else 0.0
        rate_b = day_sum[1] / n[1] if n[1] else 0.0
        lifts.append(rate_b / rate_a - 1.0 if rate_a > 0.0 else None)
    return looks, lifts


def _naive_p(look: sequential.Look, kind: str) -> float | None:
    if look.n_a < 2 or look.n_b < 2:
        return None
    if kind == "conversion":
        return stats.two_proportion_ztest(
            round(look.mean_a * look.n_a), look.n_a, round(look.mean_b * look.n_b), look.n_b
        ).p_value
    return stats.welch_from_stats(
        look.mean_a, look.var_a, look.n_a, look.mean_b, look.var_b, look.n_b
    ).p_value


def _compare_conversion(a: list[float], b: list[float], alpha: float) -> stats.Comparison:
    return stats.two_proportion_ztest(int(sum(a)), len(a), int(sum(b)), len(b), alpha)


def analyze(conn: sqlite3.Connection, info: LoadInfo, cfg: Config) -> dict:
    """Run the whole analysis and return a JSON-ready dictionary."""
    stats.check_alpha(cfg.alpha)
    if not (cfg.conversions or cfg.revenues or cfg.counts or cfg.ratios):
        raise InputError("name at least one metric: --conversion, --revenue, --count or --ratio")
    lo, hi = conn.execute(
        "SELECT MIN(ts), MAX(ts) FROM events WHERE variant IS NOT NULL AND variant <> ''"
    ).fetchone()
    if lo is None:
        raise InputError("no rows have a variant, so there is no experiment to analyse")
    start = cfg.start if cfg.start is not None else int(lo)
    end = cfg.end if cfg.end is not None else int(hi) + 1
    if start >= end:
        raise InputError("--start must be before --end")
    control, treatment, group_counts = _pick_groups(conn, cfg, start, end)

    conn.execute("DROP TABLE IF EXISTS temp.assigned")
    conn.execute(
        ASSIGN_SQL, {"control": control, "treatment": treatment, "start": start, "end": end}
    )
    conn.execute("CREATE UNIQUE INDEX temp.assigned_user ON assigned (user_id)")
    both = conn.execute("SELECT COUNT(*) FROM assigned WHERE n_variants > 1").fetchone()[0]
    users = _Users(
        (uid, 0 if v == control else 1, ts)
        for uid, v, ts in conn.execute(
            "SELECT user_id, variant, first_ts FROM assigned WHERE n_variants = 1"
        )
    )
    n_a, n_b = len(users.idx_a), len(users.idx_b)
    if n_a < 2 or n_b < 2:
        raise InputError(
            f"too few users to compare: {n_a} in {control!r} and {n_b} in {treatment!r}"
        )
    first_day, last_day = start // DAY, (end - 1) // DAY
    elapsed_days = None if cfg.no_time else (end - start) / DAY
    warnings: list[str] = []
    if both:
        share = both / (users.n + both)
        warnings.append(
            f"{both} user(s) ({share:.2%}) appear in both groups and were left out. "
            "A user should only ever see one version."
        )
    others = sorted(set(group_counts) - {control, treatment})
    if others:
        warnings.append(f"Other groups in the data were ignored: {', '.join(others)}.")

    srm = guardrails.srm_check([n_a, n_b], list(cfg.split), cfg.srm_threshold)

    # ---- metric data ------------------------------------------------------
    needed: list[str] = []
    for ev in (
        cfg.conversions
        + cfg.revenues
        + cfg.counts
        + [e for pair in cfg.ratios for e in pair]
        + [g[0] for g in cfg.guardrail_events]
    ):
        if ev not in needed:
            needed.append(ev)
    data = {ev: _EventData(conn, users, ev, end) for ev in needed}
    for ev, d in data.items():
        if d.rows == 0:
            warnings.append(f"No '{ev}' events were found for users in the experiment.")

    pre_cache: dict[str, tuple[list[float], list[float], list[float]]] = {}

    def pre_period(event: str):
        if event not in pre_cache:
            pre_start = 0 if cfg.pre_days is None else start - cfg.pre_days * DAY
            act, cnt, tot = [0.0] * users.n, [0.0] * users.n, [0.0] * users.n
            params = {"event": event, "pre_start": pre_start, "start": start}
            for uid, all_events, n, total in conn.execute(PRE_SQL, params):
                i = users.index.get(uid)
                if i is not None:
                    act[i], cnt[i], tot[i] = float(all_events), float(n or 0), float(total or 0.0)
            pre_cache[event] = (act, cnt, tot)
        return pre_cache[event]

    def try_cuped(values: list[float], event: str, kind: str):
        act, cnt, tot = pre_period(event)
        candidates = (
            [("pre-period value of the same event", tot)] if kind == "revenue" else []
        ) + [
            ("pre-period count of the same event", cnt),
            ("pre-period activity (all events)", act),
        ]
        for name, cov in candidates:
            ya, yb = users.split(values)
            xa, xb = users.split(cov)
            try:
                res = guardrails.cuped(ya, xa, yb, xb, cfg.alpha)
            except stats.StatsError:
                continue
            return {"covariate": name} | res.to_dict(), res.comparison
        return None, None

    metrics: list[dict] = []

    def add_metric(key, label, kind, role, event, values=None, bad=None, ratio=None):
        entry: dict = {
            "key": key,
            "label": label,
            "kind": kind,
            "role": role,
            "bad_direction": bad,
            "bootstrap": None,
            "winsor": None,
            "cuped": None,
            "warnings": [],
        }
        if kind == "ratio":
            num, den = ratio
            na, nb_ = users.split(num)
            da, db = users.split(den)
            try:
                main = stats.delta_ratio_test(na, da, nb_, db, cfg.alpha)
            except stats.StatsError as exc:
                raise InputError(f"cannot compute {label}: {exc}") from None
            entry["result"] = main.to_dict()
            entry["final"] = main.to_dict()
            entry["sd"] = math.sqrt(max(main.se**2 * (n_a * n_b) / (n_a + n_b), 0.0))
            metrics.append(entry)
            return entry
        a, b = users.split(values)
        if kind == "conversion":
            main = _compare_conversion(a, b, cfg.alpha)
            entry["warnings"] += guardrails.sample_warnings(n_a, n_b, int(sum(a)), int(sum(b)))
        else:
            raw = stats.welch_ttest(a, b, cfg.alpha)
            main = raw
            used_a, used_b = a, b
            if cfg.winsorize is not None:
                w = guardrails.winsorize(a, b, cfg.winsorize)
                used_a, used_b = w.values_a, w.values_b
                main = stats.welch_ttest(used_a, used_b, cfg.alpha)
                entry["winsor"] = {
                    "percentile": w.percentile,
                    "cap": w.cap,
                    "capped_control": w.capped_a,
                    "capped_treatment": w.capped_b,
                    "raw": raw.to_dict(),
                }
                capped = dict(zip(users.idx_a + users.idx_b, used_a + used_b, strict=True))
                values = [capped[i] for i in range(users.n)]
            if cfg.bootstrap:
                entry["bootstrap"] = stats.bootstrap_diff(
                    used_a, used_b, cfg.bootstrap, cfg.seed, cfg.alpha
                ).to_dict()
            buyers = min(sum(1 for v in a if v), sum(1 for v in b if v))
            if buyers < 30:
                entry["warnings"].append(
                    f"Only {buyers} users in one group have a non-zero value; "
                    "averages built on so few are unstable."
                )
        entry["result"] = main.to_dict()
        final = main
        if cfg.cuped and role != "guardrail":
            detail, adjusted = try_cuped(values, event, kind)
            if detail is None:
                entry["warnings"].append(
                    "CUPED was requested but there is no usable pre-period data for this metric."
                )
            else:
                entry["cuped"] = detail
                final = adjusted
        entry["final"] = final.to_dict()
        pooled_var = (stats.variance(a) * (len(a) - 1) + stats.variance(b) * (len(b) - 1)) / (
            len(a) + len(b) - 2
        )
        entry["sd"] = math.sqrt(pooled_var)
        metrics.append(entry)
        return entry

    role = "primary"
    for ev in cfg.conversions:
        col = [1.0 if c > 0 else 0.0 for c in data[ev].count]
        add_metric(f"conversion:{ev}", f"Conversion to '{ev}'", "conversion", role, ev, col)
        role = "secondary"
    for ev in cfg.revenues:
        if not data[ev].has_values and data[ev].rows:
            warnings.append(
                f"'{ev}' events carry no value, so the value per user is 0 for everyone."
            )
        add_metric(
            f"revenue:{ev}", f"Value per user from '{ev}'", "revenue", role, ev, data[ev].total
        )
        role = "secondary"
    for ev in cfg.counts:
        add_metric(f"count:{ev}", f"'{ev}' events per user", "count", role, ev, data[ev].count)
        role = "secondary"
    for num, den in cfg.ratios:
        add_metric(
            f"ratio:{num}/{den}",
            f"'{num}' per '{den}'",
            "ratio",
            role,
            num,
            ratio=(data[num].count, data[den].count),
        )
        role = "secondary"
    for ev, bad in cfg.guardrail_events:
        col = [1.0 if c > 0 else 0.0 for c in data[ev].count]
        add_metric(
            f"guardrail:{ev}",
            f"Guardrail: share with '{ev}'",
            "conversion",
            "guardrail",
            ev,
            col,
            bad=bad,
        )

    # ---- multiple comparisons across everything except the primary metric --
    side = [m for m in metrics if m["role"] != "primary"]
    if side:
        ps = [m["final"]["p_value"] for m in side]
        for m, bh, bf in zip(
            side, guardrails.benjamini_hochberg(ps), guardrails.bonferroni(ps), strict=True
        ):
            m["p_adjusted"] = {"benjamini_hochberg": bh, "bonferroni": bf, "family_size": len(ps)}

    primary = metrics[0]
    pm = primary["final"]

    # ---- sample size plan ---------------------------------------------------
    ratio = cfg.split[1] / cfg.split[0]
    baseline = cfg.baseline if cfg.baseline is not None else primary["result"]["mean_a"]
    plan: dict = {
        "baseline": baseline,
        "baseline_source": "given" if cfg.baseline is not None else "measured in control",
        "mde_relative": cfg.mde,
        "alpha": cfg.alpha,
        "power": cfg.power,
        "n_control": n_a,
        "n_treatment": n_b,
        "elapsed_days": elapsed_days,
    }
    try:
        if primary["kind"] == "conversion":
            need_a = power.sample_size_proportions(
                baseline, baseline * (1 + cfg.mde), cfg.power, ratio, cfg.alpha
            )
            achieved = power.mde_proportions(baseline, n_a, cfg.power, n_b / n_a, cfg.alpha)
        else:
            need_a = power.sample_size_means(
                baseline * cfg.mde, primary["sd"], cfg.power, ratio, cfg.alpha
            )
            achieved = power.mde_means(primary["sd"], n_a, cfg.power, n_b / n_a, cfg.alpha)
        need_a = math.ceil(need_a)
        need_b = math.ceil(need_a * ratio)
        short_a, short_b = max(0, need_a - n_a), max(0, need_b - n_b)
        more_days = None
        if elapsed_days:
            per_day_a = n_a / elapsed_days
            per_day_b = n_b / elapsed_days
            more_days = math.ceil(max(short_a / per_day_a, short_b / per_day_b))
        plan |= {
            "required_control": need_a,
            "required_treatment": need_b,
            "progress": min(n_a / need_a, n_b / need_b),
            "reached": short_a == 0 and short_b == 0,
            "more_days": more_days,
            "more_users_per_group": max(short_a, short_b),
            "achieved_mde_relative": achieved / baseline if baseline > 0 else None,
        }
    except (stats.StatsError, ZeroDivisionError) as exc:
        plan |= {"required_control": None, "reached": False, "more_days": None, "error": str(exc)}
        warnings.append(f"Could not plan a sample size for the primary metric: {exc}")

    # ---- day by day: always-valid p-value and novelty -----------------------
    seq = None
    novelty = None
    daily_out: list[dict] = []
    timed = not cfg.no_time
    if (
        timed
        and primary["kind"] in ("conversion", "revenue", "count")
        and baseline
        and baseline > 0
    ):
        event = primary["key"].split(":", 1)[1]
        looks, lifts = _daily_looks(users, data[event], primary["kind"], first_day, last_day)
        tau = abs(cfg.mde) * baseline
        path = sequential.msprt_path(looks, tau, cfg.alpha)
        for d, (look, step, lift) in enumerate(zip(looks, path, lifts, strict=True)):
            cum_lift = look.mean_b / look.mean_a - 1.0 if look.mean_a > 0 else None
            daily_out.append(
                {
                    "day": first_day + d,
                    "n_control": look.n_a,
                    "n_treatment": look.n_b,
                    "cumulative_lift": cum_lift,
                    "day_lift": lift,
                    "naive_p": _naive_p(look, primary["kind"]),
                    "always_valid_p": step.p_always_valid,
                    "ci_low": step.ci_low,
                    "ci_high": step.ci_high,
                }
            )
        crossed = next((x["day"] for x in daily_out if x["always_valid_p"] < cfg.alpha), None)
        naive_crossed = next(
            (x["day"] for x in daily_out if x["naive_p"] is not None and x["naive_p"] < cfg.alpha),
            None,
        )
        seq = {
            "method": "mixture sequential probability ratio test (mSPRT)",
            "tau": tau,
            "p_always_valid": path[-1].p_always_valid,
            "ci_low": path[-1].ci_low,
            "ci_high": path[-1].ci_high,
            "first_significant_day": crossed,
            "naive_first_significant_day": naive_crossed,
            "looks": len(path),
        }
        usable = [x for x in lifts if x is not None]
        if len(usable) == len(lifts):
            novelty = guardrails.novelty_check(usable, cfg.alpha).to_dict()
        else:
            novelty = guardrails.novelty_check([], cfg.alpha).to_dict()

    # ---- segments -----------------------------------------------------------
    segments = None
    if cfg.segments and primary["kind"] in ("conversion", "revenue", "count"):
        segments = _segments(conn, users, primary, data, cfg, start, end)
        if segments is None:
            warnings.append("--segments was requested but the log has no segment column values.")

    if cfg.no_time:
        warnings += guardrails.sample_warnings(n_a, n_b)
        warnings.append(
            "The log has no usable timestamps (--no-time), so the day-by-day checks "
            "(peeking-safe p-value, novelty, duration) were skipped."
        )
        elapsed_days = 0.0
    else:
        warnings += guardrails.sample_warnings(n_a, n_b, days=round(elapsed_days, 2))
    whole_weeks = abs(elapsed_days / 7 - round(elapsed_days / 7)) < 0.08 and elapsed_days >= 6.5
    if elapsed_days >= 7 and not whole_weeks:
        warnings.append(
            f"The experiment covers {elapsed_days:.1f} days, not a whole number of weeks, "
            "so some weekdays are counted more often than others."
        )

    return _clean(
        {
            "input": info.to_dict()
            | {
                "window_start": format_ts(start),
                "window_end": format_ts(end),
                "days": None if cfg.no_time else elapsed_days,
                "control": control,
                "treatment": treatment,
                "users_control": n_a,
                "users_treatment": n_b,
                "users_in_both": both,
            },
            "settings": {
                "alpha": cfg.alpha,
                "power": cfg.power,
                "mde_relative": cfg.mde,
                "planned_split": list(cfg.split),
                "winsorize": cfg.winsorize,
                "cuped": cfg.cuped,
                "bootstrap": cfg.bootstrap,
                "seed": cfg.seed,
            },
            "srm": srm.to_dict(),
            "metrics": metrics,
            "plan": plan,
            "sequential": seq,
            "daily": daily_out,
            "novelty": novelty,
            "segments": segments,
            "warnings": warnings,
            "primary_p": pm["p_value"],
        }
    )


def _segments(conn, users: _Users, primary: dict, data, cfg: Config, start: int, end: int):
    seg_of: list[str | None] = [None] * users.n
    found = False
    for uid, segment, _ in conn.execute(SEGMENT_SQL, {"start": start, "end": end}):
        i = users.index.get(uid)
        if i is not None:
            seg_of[i] = str(segment)
            found = True
    if not found:
        return None
    event = primary["key"].split(":", 1)[1]
    if primary["kind"] == "conversion":
        col = [1.0 if c > 0 else 0.0 for c in data[event].count]
    elif primary["kind"] == "count":
        col = data[event].count
    else:
        col = data[event].total
    sizes: dict[str, int] = {}
    for s in seg_of:
        sizes[s or "(none)"] = sizes.get(s or "(none)", 0) + 1
    keep = set(sorted(sizes, key=lambda k: (-sizes[k], k))[:MAX_SEGMENTS])
    buckets: dict[str, tuple[list[float], list[float]]] = {}
    for i, s in enumerate(seg_of):
        name = s or "(none)"
        name = name if name in keep else "(other)"
        buckets.setdefault(name, ([], []))[users.arm[i]].append(col[i])
    rows = []
    segs = []
    for name in sorted(buckets, key=lambda k: (-len(buckets[k][0]) - len(buckets[k][1]), k)):
        a, b = buckets[name]
        row: dict = {"segment": name, "n_control": len(a), "n_treatment": len(b)}
        if len(a) >= 2 and len(b) >= 2:
            if primary["kind"] == "conversion":
                res = _compare_conversion(a, b, cfg.alpha)
            else:
                res = stats.welch_ttest(a, b, cfg.alpha)
            row |= {"result": res.to_dict()}
            segs.append(guardrails.Segment(name, len(a), res.mean_a, len(b), res.mean_b))
        rows.append(row)
    tested = [r for r in rows if "result" in r]
    ps = [r["result"]["p_value"] for r in tested]
    for r, bh, bf in zip(
        tested, guardrails.benjamini_hochberg(ps), guardrails.bonferroni(ps), strict=True
    ):
        r["p_adjusted"] = {"benjamini_hochberg": bh, "bonferroni": bf, "family_size": len(ps)}
    simpson = None
    if len(segs) >= 2:
        simpson = guardrails.simpson_check(segs).to_dict()
    return {"rows": rows, "simpson": simpson}
