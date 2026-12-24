import os
import sqlite3
import sys

import pytest

from abkit import events
from abkit.events import InputError


def count(conn) -> int:
    return conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]


def test_parse_timestamp_formats():
    base = 1772357400  # 2026-03-01 09:30:00 UTC
    for text in (
        "2026-03-01T09:30:00Z",
        "2026-03-01 09:30:00",
        "2026-03-01T09:30:00+00:00",
        "2026-03-01T15:00:00+05:30",
        "2026-03-01 09:30:00 UTC",
        "1772357400",
        "1772357400.75",
        "1772357400123",
        "  2026-03-01T09:30:00Z  ",
    ):
        assert events.parse_timestamp(text) == base, text
    assert events.parse_timestamp("2026-03-01") == base - 9 * 3600 - 1800
    for bad in ("", "yesterday", "2026-13-45", "12/31/2026 nope", "1960-01-01", "nan", "-5"):
        with pytest.raises((ValueError, OverflowError)):
            events.parse_timestamp(bad)
    with pytest.raises(InputError):
        events.parse_date_arg("next tuesday")
    assert events.format_day(base // 86400) == "2026-03-01"


def test_load_basic_csv(write_log):
    path = write_log(
        [
            ("u1", "2026-03-01T10:00:00Z", "visit", "control", "", "mobile"),
            ("u1", "2026-03-01T10:05:00Z", "purchase", "control", "19.99", "mobile"),
            ("u2", "2026-03-01T11:00:00Z", "visit", "treatment", "", ""),
        ]
    )
    conn, info = events.open_log(path)
    assert info.rows == 3 and info.bad_rows == 0 and info.kind == "csv"
    rows = conn.execute("SELECT * FROM events ORDER BY ts").fetchall()
    assert rows[1] == ("u1", 1772359500, "purchase", "control", 19.99, "mobile")
    assert rows[2][3] == "treatment" and rows[2][4] is None and rows[2][5] is None


def test_crlf_bom_and_unicode(write_log):
    path = write_log(
        [
            ("用户-1", "2026-03-01T10:00:00Z", "покупка", "control", "5", "日本"),
            ("user 😀", "2026-03-01T10:00:01Z", "café ☕", "treatment", "7.5", "🇮🇳"),
            ('quoted, "name"', "2026-03-01T10:00:02Z", "line\nbreak", "control", "", ""),
        ],
        newline="\r\n",
        encoding="utf-8-sig",
    )
    conn, info = events.open_log(path)
    assert info.rows == 3 and info.bad_rows == 0
    got = {r[0]: r for r in conn.execute("SELECT * FROM events")}
    assert got["用户-1"][2] == "покупка" and got["用户-1"][5] == "日本"
    assert got["user 😀"][2] == "café ☕" and got["user 😀"][4] == 7.5
    assert got['quoted, "name"'][2] == "line\nbreak"
    # No stray carriage returns or byte-order marks survived.
    assert all("\r" not in str(c) and "﻿" not in str(c) for r in got.values() for c in r)


def test_bad_rows_are_skipped_and_counted(write_log):
    good = [(f"u{i}", "2026-03-01T10:00:00Z", "visit", "control", "", "") for i in range(60)]
    bad = [
        ("", "2026-03-01T10:00:00Z", "visit", "control", "", ""),
        ("u", "not a time", "visit", "control", "", ""),
        ("u", "2026-03-01T10:00:00Z", "buy", "control", "lots", ""),
    ]
    conn, info = events.open_log(write_log(good + bad))
    assert info.rows == 60 and info.bad_rows == 3 and count(conn) == 60
    assert len(info.bad_examples) == 3 and info.bad_examples[0].startswith("line 62")


def test_infinite_and_nan_values_are_bad_rows(write_log):
    good = [(f"u{i}", "2026-03-01", "buy", "control", "1", "") for i in range(50)]
    path = write_log(good + [("x", "2026-03-01", "buy", "control", "inf", "")])
    conn, info = events.open_log(path)
    assert info.bad_rows == 1 and "finite" in info.bad_examples[0]
    with pytest.raises(InputError):
        events.open_log(write_log([("x", "2026-03-01", "buy", "control", "nan", "")], "n.csv"))


def test_mostly_bad_file_is_refused(write_log):
    rows = [("u1", "2026-03-01", "visit", "a", "", "")] + [
        ("u", "garbage", "visit", "a", "", "") for _ in range(5)
    ]
    with pytest.raises(InputError, match="5 of 6 rows"):
        events.open_log(write_log(rows))


def test_empty_and_header_only_files(tmp_path, write_log):
    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(InputError, match="is empty"):
        events.open_log(str(empty))
    with pytest.raises(InputError, match="no rows"):
        events.open_log(write_log([]))
    blank = tmp_path / "blank.csv"
    blank.write_text("user_id,timestamp,event\n\n\n", encoding="utf-8")
    with pytest.raises(InputError, match="no rows"):
        events.open_log(str(blank))


def test_missing_file_folder_and_permission(tmp_path, write_log):
    with pytest.raises(InputError, match="file not found"):
        events.open_log(str(tmp_path / "nope.csv"))
    with pytest.raises(InputError, match="is a folder"):
        events.open_log(str(tmp_path))
    with pytest.raises(InputError, match="no input file"):
        events.open_log("")


@pytest.mark.skipif(
    sys.platform == "win32" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="chmod 000 does not block reads on Windows or for root",
)
def test_unreadable_file(write_log):
    path = write_log([("u1", "2026-03-01", "visit", "a", "", "")])
    os.chmod(path, 0)
    try:
        with pytest.raises(InputError, match="permission denied"):
            events.open_log(path)
    finally:
        os.chmod(path, 0o644)


def test_malformed_files(tmp_path):
    binary = tmp_path / "binary.csv"
    binary.write_bytes(b"user_id,timestamp,event\n\xff\xfe\x00\x80,1,x\n")
    with pytest.raises(InputError, match="not UTF-8"):
        events.open_log(str(binary))
    nul = tmp_path / "nul.csv"
    nul.write_bytes(b"user_id,timestamp,event\nu1,2026-03-01,vi\x00sit\n")
    try:  # older Pythons reject NUL bytes in CSV, newer ones read them
        conn, info = events.open_log(str(nul))
        assert info.rows == 1
    except InputError as exc:
        assert "CSV" in str(exc)
    short = tmp_path / "short.csv"
    short.write_text("user_id,timestamp,event\nu1\nu2,2026-03-01\n", encoding="utf-8")
    with pytest.raises(InputError, match="could not be read"):
        events.open_log(str(short))
    huge = tmp_path / "huge.csv"
    huge.write_text("user_id,timestamp,event\n" + "x" * 2_000_000 + ",1,e\n", encoding="utf-8")
    with pytest.raises(InputError, match="not a valid CSV"):
        events.open_log(str(huge))


def test_column_detection_and_overrides(tmp_path):
    path = tmp_path / "shop.csv"
    path.write_text(
        "event_time,event_type,visitorid,price,Group\n"
        "2026-03-01 10:00:00 UTC,view,7,,A\n"
        "1772359500000,purchase,7,12.5,A\n",
        encoding="utf-8",
    )
    conn, info = events.open_log(str(path))
    assert info.columns["user_id"] == "visitorid" and info.columns["variant"] == "Group"
    assert conn.execute(
        "SELECT user_id, event, variant, value FROM events ORDER BY ts"
    ).fetchall() == [
        ("7", "view", "A", None),
        ("7", "purchase", "A", 12.5),
    ]
    other = tmp_path / "other.csv"
    other.write_text("who,when,what\nann,2026-03-01,login\n", encoding="utf-8")
    with pytest.raises(InputError, match="--user-col, --time-col, --event-col"):
        events.open_log(str(other))
    conn, _ = events.open_log(str(other), {"user_id": "who", "ts": "WHEN", "event": "what"})
    assert count(conn) == 1
    with pytest.raises(InputError, match="'nope' not found"):
        events.open_log(str(other), {"user_id": "nope"})


def test_max_rows(write_log):
    path = write_log([(f"u{i}", "2026-03-01", "visit", "a", "", "") for i in range(20)])
    with pytest.raises(InputError, match="more than 10 rows"):
        events.open_log(path, max_rows=10)
    conn, _ = events.open_log(path, max_rows=20)
    assert count(conn) == 20


def test_sqlite_round_trip_is_read_only(tmp_path, write_log):
    csv_path = write_log(
        [("u1", "2026-03-01", "visit", "a", "", ""), ("u2", "2026-03-02", "buy", "b", "3", "x")]
    )
    db = tmp_path / "events with space.db"
    conn = events.new_database(str(db))
    events.load_csv(conn, csv_path)
    events.create_indexes(conn)
    conn.close()
    assert events.is_sqlite_file(str(db))
    conn, info = events.open_log(str(db))
    assert info.kind == "sqlite" and info.rows == 2
    with pytest.raises(sqlite3.OperationalError):
        conn.execute("DELETE FROM events")
    conn.execute("CREATE TEMP TABLE scratch AS SELECT * FROM events")  # temp tables still work
    assert events.time_range(conn) == (1772323200, 1772409600)
    conn.close()


def test_sqlite_with_wrong_shape(tmp_path):
    no_table = tmp_path / "a.db"
    con = sqlite3.connect(no_table)
    con.execute("CREATE TABLE other (x)")
    con.commit()
    con.close()
    with pytest.raises(InputError, match="no table called 'events'"):
        events.open_log(str(no_table))
    wrong = tmp_path / "b.db"
    con = sqlite3.connect(wrong)
    con.execute("CREATE TABLE events (user_id, ts, event)")
    con.commit()
    con.close()
    with pytest.raises(InputError, match="missing column"):
        events.open_log(str(wrong))
    text_ts = tmp_path / "c.db"
    con = sqlite3.connect(text_ts)
    con.execute("CREATE TABLE events (user_id, ts, event, variant, value, segment)")
    con.execute("INSERT INTO events VALUES ('u', '2026-03-01', 'e', NULL, NULL, NULL)")
    con.commit()
    con.close()
    with pytest.raises(InputError, match="whole seconds"):
        events.open_log(str(text_ts))
    empty = tmp_path / "d.db"
    con = events.new_database(str(empty))
    con.close()
    with pytest.raises(InputError, match="no events"):
        events.open_log(str(empty))
    fake = tmp_path / "e.db"
    fake.write_bytes(events.SQLITE_MAGIC + b"garbage" * 100)
    with pytest.raises(InputError):
        events.open_log(str(fake))
