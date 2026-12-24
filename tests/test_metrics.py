import random

import pytest

from abkit import events, metrics
from abkit.events import DAY, InputError

T0 = 1772323200  # 2026-03-01 00:00:00 UTC, a Sunday


def make_db(rows):
    """rows: (user, seconds after T0, event[, value])."""
    conn = events.new_database()
    conn.executemany(
        "INSERT INTO events VALUES (?, ?, ?, NULL, ?, NULL)",
        [(r[0], T0 + r[1], r[2], r[3] if len(r) > 3 else None) for r in rows],
    )
    events.create_indexes(conn)
    return conn


HOUR = 3600
FUNNEL_ROWS = [
    ("a", 0, "view"), ("a", 60, "cart"), ("a", 300, "buy"),  # full funnel, 5 minutes
    ("b", 0, "view"), ("b", 2 * HOUR, "cart"), ("b", 30 * HOUR, "buy"),  # slow buyer
    ("c", 0, "view"), ("c", 100, "cart"),  # drops after cart
    ("d", 0, "view"),  # only views
    ("e", 50, "cart"), ("e", 60, "buy"),  # never viewed: not in the funnel
    ("f", 500, "buy"), ("f", 600, "view"), ("f", 700, "cart"),  # bought BEFORE viewing
    ("g", 0, "view"), ("g", 10, "view"), ("g", 20, "buy"), ("g", 30, "cart"),  # buy before cart
]  # fmt: skip


def test_funnel_counts_order_and_median():
    conn = make_db(FUNNEL_ROWS)
    steps = metrics.funnel(conn, ["view", "cart", "buy"], T0, T0 + 10 * DAY)
    assert [s.users for s in steps] == [6, 5, 2]
    assert steps[1].share_of_first == pytest.approx(5 / 6)
    assert steps[2].share_of_previous == pytest.approx(2 / 5)
    assert steps[2].drop_off == pytest.approx(3 / 5)
    assert steps[0].median_seconds_from_first is None
    # view->cart times: a 60, b 7200, c 100, f 100, g 30  -> median 100
    assert steps[1].median_seconds_from_first == 100
    # view->buy times: a 300, b 108000 -> median of two is their average
    assert steps[2].median_seconds_from_first == (300 + 30 * HOUR) / 2


def test_funnel_time_window_and_date_range():
    conn = make_db(FUNNEL_ROWS)
    day = metrics.funnel(conn, ["view", "cart", "buy"], T0, T0 + 10 * DAY, 24 * HOUR)
    assert [s.users for s in day] == [6, 5, 1]  # the 30-hour purchase no longer counts
    hour = metrics.funnel(conn, ["view", "cart", "buy"], T0, T0 + 10 * DAY, HOUR)
    assert [s.users for s in hour] == [6, 4, 1]
    early = metrics.funnel(conn, ["view", "cart"], T0, T0 + 90)
    assert [s.users for s in early] == [5, 2]  # only carts at 60 s (a) and 30 s (g)
    none = metrics.funnel(conn, ["nothing", "cart"], T0, T0 + DAY)
    assert [s.users for s in none] == [0, 0] and none[1].share_of_previous == 0.0


def test_funnel_validation_and_hostile_event_names():
    conn = make_db(FUNNEL_ROWS)
    with pytest.raises(InputError):
        metrics.funnel(conn, ["view"], T0, T0 + DAY)
    with pytest.raises(InputError):
        metrics.funnel(conn, ["x"] * 11, T0, T0 + DAY)
    with pytest.raises(InputError):
        metrics.funnel(conn, ["view", "cart"], T0, T0 + DAY, 0)
    # Event names are bound parameters, so SQL in them is just an unknown name.
    evil = "view'; DROP TABLE events; --"
    out = metrics.funnel(conn, [evil, "cart"], T0, T0 + DAY)
    assert [s.users for s in out] == [0, 0]
    assert conn.execute("SELECT COUNT(*) FROM events").fetchone()[0] == len(FUNNEL_ROWS)
    sql = metrics.funnel_sql(3)
    assert "DROP" not in sql and all(f":e{k}" in sql for k in (1, 2, 3))


def test_daily_retention_by_hand():
    conn = make_db(
        [
            ("a", 0, "open"),
            ("a", DAY + 5, "open"),
            ("a", 2 * DAY + 5, "open"),
            ("b", 100, "open"),
            ("b", 2 * DAY + 9, "open"),
            ("c", DAY + 1, "open"),
            ("c", DAY + 2, "open"),
            ("c", 2 * DAY + 3, "open"),
            ("d", 2 * DAY + 50, "open"),
        ]  # fmt: skip
    )
    tbl = metrics.retention(conn, T0, T0 + 3 * DAY, "day", 3)
    assert tbl.sizes == [2, 1, 1]
    assert tbl.counts == [[2, 1, 2, None], [1, 1, None, None], [1, None, None, None]]
    assert tbl.rates()[0] == [1.0, 0.5, 1.0, None]
    # Day 1 pooled over the cohorts old enough to have a day 1: (1 + 1) / (2 + 1)
    assert tbl.average() == pytest.approx([1.0, 2 / 3, 1.0, None])


def test_retention_events_and_weeks_start_on_monday():
    conn = make_db(
        [
            ("a", 0, "signup"),  # Sunday 1 March
            ("a", DAY, "visit"),  # Monday 2 March: the next week
            ("a", 8 * DAY, "visit"),  # Monday 9 March
            ("b", DAY, "signup"),  # Monday 2 March
            ("b", 6 * DAY, "visit"),  # Sunday 8 March: same week as signup
            ("c", 2 * DAY, "visit"),  # never signed up
        ]
    )
    tbl = metrics.retention(conn, T0, T0 + 9 * DAY, "week", 2, "signup", "visit")
    assert tbl.sizes == [1, 1]
    assert tbl.counts[0] == [0, 1, 1]  # a: no visit in the signup week, then weeks 1 and 2
    assert tbl.counts[1] == [1, 0, None]  # b: visited in week 0; week 2 not reached yet
    with pytest.raises(InputError):
        metrics.retention(conn, T0, T0 + DAY, "month", 3)
    with pytest.raises(InputError):
        metrics.retention(conn, T0, T0 + DAY, "day", 0)
    assert "JOIN active AS a" in metrics.retention_sql(True, True)


def brute_force_active(rows, first_day, last_day, mau_days):
    by_day: dict[int, set] = {}
    for user, offset, _ in rows:
        by_day.setdefault((T0 + offset) // DAY, set()).add(user)
    out = []
    for day in range(first_day, last_day + 1):

        def window(width, day=day):
            users = set()
            for d in range(day - width + 1, day + 1):
                users |= by_day.get(d, set())
            return len(users)

        out.append((day, window(1), window(7), window(mau_days)))
    return out


def test_active_users_matches_brute_force():
    rng = random.Random(1)
    rows = []
    for u in range(300):
        for _ in range(rng.randint(1, 12)):
            day = min(59, int(rng.expovariate(1 / 15)))
            rows.append((f"u{u}", day * DAY + rng.randrange(DAY), "x"))
    rows += [("gap", 70 * DAY, "x")]  # ten silent days, then one user
    conn = make_db(rows)
    end = T0 + 71 * DAY
    for mau_days in (28, 30, 7):
        au = metrics.active_users(conn, T0, end, mau_days)
        got = [(d.day, d.dau, d.wau, d.mau) for d in au.days]
        assert got == brute_force_active(rows, T0 // DAY, (end - 1) // DAY, mau_days)
        assert all(d.dau <= d.wau <= d.mau or mau_days == 7 for d in au.days)
    au = metrics.active_users(conn, T0, end, 28)
    assert 0 < au.stickiness <= 1 and au.days[-1].dau == 1 and au.days[-5].dau == 0
    with pytest.raises(InputError):
        metrics.active_users(conn, T0, end, 3)


def test_metric_tree_multiplies_back():
    conn = make_db(
        [
            ("a", 0, "view"),
            ("a", 10, "buy", 20.0),
            ("a", DAY, "buy", 40.0),
            ("b", 5, "view"),
            ("b", 50, "buy", 30.0),
            ("c", 7, "view"),
            ("d", 9, "view"),
        ]  # fmt: skip
    )
    tree = metrics.metric_tree(conn, "buy", T0, T0 + 2 * DAY)
    assert tree.north_star.value == 90.0
    assert [round(f.value, 6) for f in tree.factors] == [4, 0.5, 1.5, 30.0]
    assert tree.product() == pytest.approx(tree.north_star.value)
    no_value = metrics.metric_tree(conn, "view", T0, T0 + 2 * DAY)
    assert no_value.north_star.value == 4 and len(no_value.factors) == 3
    assert no_value.product() == pytest.approx(4)
    missing = metrics.metric_tree(conn, "refund", T0, T0 + 2 * DAY)
    assert missing.north_star.value == 0 and missing.factors[2].value == 0.0
    with pytest.raises(InputError):
        metrics.metric_tree(conn, "buy", T0 + 50 * DAY, T0 + 51 * DAY)
    change = metrics.tree_change(
        metrics.metric_tree(conn, "buy", T0, T0 + DAY),
        metrics.metric_tree(conn, "buy", T0 + DAY, T0 + 2 * DAY),
    )
    shares = [c["share_of_change"] for c in change]
    assert sum(shares) == pytest.approx(1.0)  # the factors explain the whole move
