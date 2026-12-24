"""Product metrics straight from the event log, written as SQL.

Every query here runs on SQLite with bound parameters (the ``:name`` markers).
The SQL text is kept in plain constants so it can be printed with
``--show-sql`` and read in the README.
"""

from __future__ import annotations

import math
import sqlite3
from dataclasses import asdict, dataclass

from abkit.events import DAY, InputError

FOREVER = 10**12  # "no time limit" for funnel windows, in seconds

# --------------------------------------------------------------------------
# Funnel
# --------------------------------------------------------------------------

FUNNEL_FIRST_STEP = """step1 AS (
    SELECT user_id, MIN(ts) AS t1
    FROM events
    WHERE event = :e1 AND ts >= :start AND ts < :end
    GROUP BY user_id
)"""

FUNNEL_NEXT_STEP = """step{k} AS (
    SELECT s.user_id, s.t1, MIN(e.ts) AS t{k}
    FROM step{j} AS s
    JOIN events AS e
      ON e.user_id = s.user_id
     AND e.event = :e{k}
     AND e.ts >= s.t{j}              -- happens after the previous step
     AND e.ts <= s.t1 + :window      -- and within the time limit of step 1
     AND e.ts < :end
    GROUP BY s.user_id
)"""

FUNNEL_COUNT_FIRST = "SELECT 1 AS step, COUNT(*) AS users, NULL AS median_seconds FROM step1"

# The median uses window functions: number the rows in order, count them,
# then average the middle one (odd count) or the middle two (even count).
FUNNEL_COUNT_NEXT = """SELECT {k}, COUNT(*),
       (SELECT AVG(d) FROM (
            SELECT t{k} - t1 AS d,
                   ROW_NUMBER() OVER (ORDER BY t{k} - t1) AS rn,
                   COUNT(*) OVER () AS n
            FROM step{k})
        WHERE rn IN ((n + 1) / 2, (n + 2) / 2))
FROM step{k}"""


def funnel_sql(n_steps: int) -> str:
    """Build the funnel query for a given number of steps. Only the *shape*
    of the query depends on the input (how many steps); every value is bound."""
    if not 2 <= n_steps <= 10:
        raise InputError("a funnel needs between 2 and 10 steps")
    ctes = [FUNNEL_FIRST_STEP]
    selects = [FUNNEL_COUNT_FIRST]
    for k in range(2, n_steps + 1):
        ctes.append(FUNNEL_NEXT_STEP.format(k=k, j=k - 1))
        selects.append(FUNNEL_COUNT_NEXT.format(k=k))
    return "WITH " + ",\n".join(ctes) + "\n" + "\nUNION ALL\n".join(selects) + "\nORDER BY 1"


@dataclass(frozen=True)
class FunnelStep:
    step: int
    event: str
    users: int
    share_of_first: float  # of the users who did step 1
    share_of_previous: float  # of the users who did the step before
    drop_off: float  # 1 - share_of_previous
    median_seconds_from_first: float | None

    def to_dict(self) -> dict:
        return asdict(self)


def funnel(
    conn: sqlite3.Connection,
    steps: list[str],
    start: int,
    end: int,
    window_seconds: int | None = None,
) -> list[FunnelStep]:
    """Users reaching each step in order, with drop-off and time to convert.

    A user counts for step k if they did event k at or after the time they
    did step k-1, and no later than ``window_seconds`` after their *first*
    step-1 event.
    """
    if window_seconds is not None and window_seconds <= 0:
        raise InputError("the funnel window must be positive")
    params: dict[str, object] = {
        "start": start,
        "end": end,
        "window": window_seconds if window_seconds is not None else FOREVER,
    }
    for i, name in enumerate(steps, start=1):
        params[f"e{i}"] = name
    rows = conn.execute(funnel_sql(len(steps)), params).fetchall()
    out: list[FunnelStep] = []
    first = prev = None
    for (step, users, median), name in zip(rows, steps, strict=True):
        first = users if first is None else first
        of_first = users / first if first else 0.0
        of_prev = users / prev if prev else (1.0 if prev is None else 0.0)
        out.append(FunnelStep(step, name, users, of_first, of_prev, 1.0 - of_prev, median))
        prev = users
    return out


# --------------------------------------------------------------------------
# Cohort retention
# --------------------------------------------------------------------------

# :period is 86400 (days) or 604800 (weeks). :shift moves the week boundary
# to Monday (1 January 1970 was a Thursday, so shift by three days).
RETENTION_SQL = """WITH first_seen AS (
    SELECT user_id, MIN((ts + :shift) / :period) AS cohort
    FROM events
    WHERE ts >= :start AND ts < :end {cohort_filter}
    GROUP BY user_id
),
active AS (
    SELECT DISTINCT user_id, (ts + :shift) / :period AS period
    FROM events
    WHERE ts >= :start AND ts < :end {return_filter}
)
-- Self-join: every user's first period against every period they came back.
SELECT f.cohort, a.period - f.cohort AS n, COUNT(*) AS users
FROM first_seen AS f
JOIN active AS a
  ON a.user_id = f.user_id AND a.period >= f.cohort
GROUP BY f.cohort, n
ORDER BY f.cohort, n"""

COHORT_SIZE_SQL = """SELECT cohort, COUNT(*) FROM (
    SELECT user_id, MIN((ts + :shift) / :period) AS cohort
    FROM events
    WHERE ts >= :start AND ts < :end {cohort_filter}
    GROUP BY user_id
) GROUP BY cohort ORDER BY cohort"""


def retention_sql(with_cohort_event: bool, with_return_event: bool) -> str:
    return RETENTION_SQL.format(
        cohort_filter="AND event = :cohort_event" if with_cohort_event else "",
        return_filter="AND event = :return_event" if with_return_event else "",
    )


@dataclass(frozen=True)
class RetentionTable:
    period: str  # "day" or "week"
    cohorts: list[int]  # period index of each cohort
    sizes: list[int]
    counts: list[list[int | None]]  # counts[i][n]; None = not observable yet
    last_period: int

    def rates(self) -> list[list[float | None]]:
        return [
            [None if c is None else (c / size if size else 0.0) for c in row]
            for row, size in zip(self.counts, self.sizes, strict=True)
        ]

    def average(self) -> list[float | None]:
        """Retention per period N, pooled over the cohorts old enough to
        have reached period N (weighted by cohort size)."""
        width = max((len(r) for r in self.counts), default=0)
        out: list[float | None] = []
        for n in range(width):
            num = den = 0
            for row, size in zip(self.counts, self.sizes, strict=True):
                if n < len(row) and row[n] is not None:
                    num += row[n]
                    den += size
            out.append(num / den if den else None)
        return out

    def to_dict(self) -> dict:
        return {
            "period": self.period,
            "cohorts": self.cohorts,
            "sizes": self.sizes,
            "counts": self.counts,
            "rates": self.rates(),
            "average": self.average(),
        }


def retention(
    conn: sqlite3.Connection,
    start: int,
    end: int,
    period: str = "day",
    periods: int = 7,
    cohort_event: str | None = None,
    return_event: str | None = None,
) -> RetentionTable:
    """Cohort retention table.

    A user's cohort is the day (or week) of their first event (or first
    ``cohort_event``). The cell for period N is the number of that cohort's
    users who were active again exactly N periods later. Cells the data
    cannot know yet (the cohort is too young) are ``None``, not zero.
    """
    if period not in ("day", "week"):
        raise InputError("the retention period must be 'day' or 'week'")
    if not 1 <= periods <= 365:
        raise InputError("the number of periods must be between 1 and 365")
    seconds = DAY if period == "day" else 7 * DAY
    shift = 0 if period == "day" else 3 * DAY
    params: dict[str, object] = {"start": start, "end": end, "period": seconds, "shift": shift}
    if cohort_event:
        params["cohort_event"] = cohort_event
    size_sql = COHORT_SIZE_SQL.format(
        cohort_filter="AND event = :cohort_event" if cohort_event else ""
    )
    sizes = dict(conn.execute(size_sql, params).fetchall())
    if return_event:
        params["return_event"] = return_event
    rows = conn.execute(retention_sql(bool(cohort_event), bool(return_event)), params).fetchall()
    last = (end - 1 + shift) // seconds
    cohorts = sorted(sizes)
    grid: dict[int, list[int | None]] = {}
    for c in cohorts:
        observable = min(periods, last - c) + 1
        grid[c] = [0] * observable + [None] * (periods + 1 - observable)
    for cohort, n, users in rows:
        if n <= periods and cohort in grid:
            grid[cohort][n] = users
    return RetentionTable(
        period, cohorts, [sizes[c] for c in cohorts], [grid[c] for c in cohorts], last
    )


# --------------------------------------------------------------------------
# DAU / WAU / MAU
# --------------------------------------------------------------------------

# A user who is active on a day stays "active in the last W days" for W days,
# or until the day they are next active (when their next row takes over).
# LEAD() finds that next day. Each row then adds +1 on its day and -1 when it
# stops counting; a running SUM() turns those changes into daily totals.
# This counts each user once per day without a slow COUNT(DISTINCT) per window.
ACTIVE_USERS_SQL = """WITH daily AS (
    SELECT DISTINCT user_id, ts / 86400 AS day
    FROM events
    WHERE ts >= :start AND ts < :end
),
spans AS (
    SELECT day,
           COALESCE(LEAD(day) OVER (PARTITION BY user_id ORDER BY day), 99999999) AS next_day
    FROM daily
),
changes AS (
    SELECT day AS d, 1 AS dau, 1 AS wau, 1 AS mau FROM spans
    UNION ALL SELECT day + 1, -1, 0, 0 FROM spans
    UNION ALL SELECT MIN(day + 7, next_day), 0, -1, 0 FROM spans
    UNION ALL SELECT MIN(day + :mau_days, next_day), 0, 0, -1 FROM spans
),
by_day AS (
    SELECT d, SUM(dau) AS dau, SUM(wau) AS wau, SUM(mau) AS mau
    FROM changes
    GROUP BY d
)
SELECT d,
       SUM(dau) OVER (ORDER BY d) AS dau,
       SUM(wau) OVER (ORDER BY d) AS wau,
       SUM(mau) OVER (ORDER BY d) AS mau
FROM by_day
ORDER BY d"""


@dataclass(frozen=True)
class ActiveDay:
    day: int
    dau: int
    wau: int
    mau: int

    @property
    def stickiness(self) -> float:
        return self.dau / self.mau if self.mau else 0.0


@dataclass(frozen=True)
class ActiveUsers:
    days: list[ActiveDay]
    mau_days: int
    full_window_from: int  # first day with a complete MAU window behind it
    avg_dau: float
    avg_wau: float
    avg_mau: float
    stickiness: float  # average DAU / MAU over days with a full window

    def to_dict(self) -> dict:
        return {
            "mau_days": self.mau_days,
            "avg_dau": self.avg_dau,
            "avg_wau": self.avg_wau,
            "avg_mau": self.avg_mau,
            "stickiness": self.stickiness,
            "full_window_from": self.full_window_from,
            "days": [asdict(d) | {"stickiness": d.stickiness} for d in self.days],
        }


def active_users(conn: sqlite3.Connection, start: int, end: int, mau_days: int = 28) -> ActiveUsers:
    """Daily, weekly (7-day) and monthly (``mau_days``-day) active users for
    every day in the range, and stickiness = DAU / MAU.

    Averages only use days that have a full window of data behind them;
    otherwise the first weeks would understate WAU and MAU.
    """
    if not 7 <= mau_days <= 90:
        raise InputError("the monthly window must be between 7 and 90 days")
    rows = conn.execute(ACTIVE_USERS_SQL, {"start": start, "end": end, "mau_days": mau_days})
    first_day, last_day = start // DAY, (end - 1) // DAY
    days: list[ActiveDay] = []
    dau = wau = mau = 0
    pending = iter(rows)
    nxt = next(pending, None)
    for day in range(first_day, last_day + 1):
        while nxt is not None and nxt[0] <= day:
            dau, wau, mau = nxt[1], nxt[2], nxt[3]
            nxt = next(pending, None)
        days.append(ActiveDay(day, dau, wau, mau))
    full_from = first_day + mau_days - 1
    full = [d for d in days if d.day >= full_from] or days
    week_full = [d for d in days if d.day >= first_day + 6] or days

    def avg(values: list[float]) -> float:
        return math.fsum(values) / len(values) if values else 0.0

    return ActiveUsers(
        days=days,
        mau_days=mau_days,
        full_window_from=min(full_from, last_day),
        avg_dau=avg([d.dau for d in days]),
        avg_wau=avg([d.wau for d in week_full]),
        avg_mau=avg([d.mau for d in full]),
        stickiness=avg([d.stickiness for d in full]),
    )


# --------------------------------------------------------------------------
# North-star metric tree
# --------------------------------------------------------------------------

TREE_SQL = """SELECT COUNT(DISTINCT user_id)                                   AS active_users,
       COUNT(DISTINCT CASE WHEN event = :event THEN user_id END)   AS payers,
       SUM(CASE WHEN event = :event THEN 1 ELSE 0 END)             AS orders,
       SUM(CASE WHEN event = :event THEN value END)                AS revenue
FROM events
WHERE ts >= :start AND ts < :end"""


@dataclass(frozen=True)
class TreeNode:
    name: str
    value: float
    unit: str  # "count", "share", "per", "money"


@dataclass(frozen=True)
class MetricTree:
    north_star: TreeNode
    factors: list[TreeNode]

    def product(self) -> float:
        out = 1.0
        for f in self.factors:
            out *= f.value
        return out

    def to_dict(self) -> dict:
        return {
            "north_star": asdict(self.north_star),
            "factors": [asdict(f) for f in self.factors],
        }


def metric_tree(conn: sqlite3.Connection, event: str, start: int, end: int) -> MetricTree:
    """Break the north-star metric into factors that multiply back to it.

    With values on the event:   revenue = active users x paying share
                                          x orders per payer x average order value
    Without values:             orders  = active users x converting share
                                          x orders per converter
    Each factor is a lever a different team can pull, which is the point of
    a metric tree.
    """
    active, payers, orders, revenue = conn.execute(
        TREE_SQL, {"event": event, "start": start, "end": end}
    ).fetchone()
    active, payers, orders = active or 0, payers or 0, orders or 0
    if active == 0:
        raise InputError("there are no events in the chosen date range")
    factors = [
        TreeNode("Active users", float(active), "count"),
        TreeNode(f"Share who did '{event}'", payers / active, "share"),
        TreeNode(
            f"'{event}' events per converting user", orders / payers if payers else 0.0, "per"
        ),
    ]
    if revenue is not None and revenue != 0:
        factors.append(TreeNode("Average value per event", revenue / orders, "money"))
        star = TreeNode(f"Total value of '{event}'", float(revenue), "money")
    else:
        star = TreeNode(f"Total '{event}' events", float(orders), "count")
    return MetricTree(star, factors)


def tree_change(before: MetricTree, after: MetricTree) -> list[dict]:
    """Explain a change in the north star by its factors.

    Because the factors multiply, their log-changes add up to the log-change
    of the north star, so each factor gets an exact share of the movement.
    """
    out = []
    total = None
    if before.north_star.value > 0 and after.north_star.value > 0:
        total = math.log(after.north_star.value / before.north_star.value)
    for b, a in zip(before.factors, after.factors, strict=False):
        change = a.value / b.value - 1.0 if b.value else None
        share = None
        if total and b.value > 0 and a.value > 0:
            share = math.log(a.value / b.value) / total
        out.append(
            {
                "name": b.name,
                "unit": b.unit,
                "before": b.value,
                "after": a.value,
                "change": change,
                "share_of_change": share,
            }
        )
    return out
