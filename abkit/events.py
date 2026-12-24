"""Reading an event log (CSV or SQLite) into one SQLite table.

The whole tool works on a single table:

    events(user_id TEXT, ts INTEGER, event TEXT, variant TEXT, value REAL, segment TEXT)

* ``ts`` is seconds since 1970-01-01 UTC, so "which day" is ``ts / 86400``.
* ``variant`` is the experiment group ("control", "treatment", ...). It may be
  empty on rows that are not part of an experiment.
* ``value`` is an optional number attached to the event (order amount, ...).
* ``segment`` is an optional label for break-downs (country, platform, ...).

A CSV file is streamed into an in-memory SQLite database; an existing SQLite
file is opened read-only. Every query elsewhere uses bound parameters; no
value from the input is ever pasted into SQL text.
"""

from __future__ import annotations

import csv
import math
import os
import sqlite3
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

DAY = 86400
BATCH = 50_000
MAX_FIELD_BYTES = 1_000_000
MAX_BAD_SHARE = 0.05
SQLITE_MAGIC = b"SQLite format 3\x00"

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    user_id TEXT NOT NULL,
    ts      INTEGER NOT NULL,
    event   TEXT NOT NULL,
    variant TEXT,
    value   REAL,
    segment TEXT
)
"""

INDEXES = (
    "CREATE INDEX IF NOT EXISTS events_event_user_ts ON events (event, user_id, ts)",
    "CREATE INDEX IF NOT EXISTS events_user_ts ON events (user_id, ts)",
)

REQUIRED_COLUMNS = ("user_id", "ts", "event")
ALL_COLUMNS = ("user_id", "ts", "event", "variant", "value", "segment")

# Header names accepted for each column when none is given on the command line.
ALIASES = {
    "user_id": ("user_id", "userid", "user", "uid", "visitorid", "visitor_id", "customer_id"),
    "ts": ("timestamp", "ts", "time", "event_time", "datetime", "date", "created_at"),
    "event": ("event", "event_name", "event_type", "name", "action"),
    "variant": ("variant", "group", "version", "arm", "experiment_group", "bucket"),
    "value": ("value", "amount", "revenue", "price"),
    "segment": ("segment", "country", "platform", "device"),
}


class InputError(Exception):
    """A problem with the input that the user can fix. Shown as one line."""


@dataclass
class LoadInfo:
    source: str
    kind: str  # "csv" or "sqlite"
    rows: int = 0
    bad_rows: int = 0
    bad_examples: list[str] = field(default_factory=list)
    columns: dict[str, str | None] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "kind": self.kind,
            "rows": self.rows,
            "bad_rows": self.bad_rows,
            "bad_examples": self.bad_examples,
        }


def parse_timestamp(text: str) -> int:
    """Turn a timestamp into whole seconds since 1970 (UTC).

    Accepts epoch seconds, epoch milliseconds (13 digits), and ISO 8601 text
    such as ``2026-03-01T09:30:00Z`` or ``2026-03-01 09:30:00``. Times without
    a time zone are taken as UTC.
    """
    s = text.strip()
    if not s:
        raise ValueError("empty timestamp")
    first = s[0]
    if first.isdigit() and ("-" not in s and ":" not in s and "/" not in s):
        num = float(s)
        if not math.isfinite(num):
            raise ValueError("timestamp is not a finite number")
        if num >= 1e11:  # too large for seconds: milliseconds
            num /= 1000.0
        return int(num)
    if s.endswith(" UTC"):
        s = s[:-4]
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    seconds = int(dt.timestamp())
    if seconds < 0:
        raise ValueError("timestamp is before 1970")
    return seconds


def parse_date_arg(text: str) -> int:
    """Parse a --start/--end value. Raises InputError with a plain message."""
    try:
        return parse_timestamp(text)
    except (ValueError, OverflowError):
        raise InputError(
            f"could not read the date {text!r}; use a form like 2026-03-01 or 2026-03-01T09:00:00"
        ) from None


def format_day(day: int) -> str:
    return datetime.fromtimestamp(day * DAY, tz=UTC).strftime("%Y-%m-%d")


def format_ts(ts: int) -> str:
    return datetime.fromtimestamp(ts, tz=UTC).strftime("%Y-%m-%d %H:%M:%S")


def _check_readable_file(path: str) -> None:
    if not path:
        raise InputError("no input file given")
    if os.path.isdir(path):
        raise InputError(f"{path} is a folder, not a file")
    if not os.path.exists(path):
        raise InputError(f"file not found: {path}")


def is_sqlite_file(path: str) -> bool:
    try:
        with open(path, "rb") as fh:
            return fh.read(len(SQLITE_MAGIC)) == SQLITE_MAGIC
    except PermissionError:
        raise InputError(f"permission denied reading {path}") from None
    except OSError as exc:
        raise InputError(f"could not read {path}: {exc.strerror or exc}") from None


def new_database(path: str | None = None) -> sqlite3.Connection:
    """Create an empty events database (in memory unless a path is given)."""
    try:
        conn = sqlite3.connect(path or ":memory:")
    except sqlite3.Error as exc:
        raise InputError(f"could not create the database {path}: {exc}") from None
    conn.execute("PRAGMA journal_mode = OFF")
    conn.execute("PRAGMA synchronous = OFF")
    conn.execute("PRAGMA temp_store = MEMORY")
    conn.execute(SCHEMA)
    return conn


def check_sqlite_version() -> None:
    if sqlite3.sqlite_version_info < (3, 25, 0):
        raise InputError(
            f"SQLite {sqlite3.sqlite_version} is too old; abkit needs 3.25 or newer "
            "for window functions"
        )


def _resolve_columns(header: list[str], wanted: dict[str, str | None]) -> dict[str, int | None]:
    """Map our six columns to positions in the CSV header."""
    lowered = [h.strip().lower() for h in header]
    out: dict[str, int | None] = {}
    for col in ALL_COLUMNS:
        asked = wanted.get(col)
        if asked:
            key = asked.strip().lower()
            if key not in lowered:
                raise InputError(
                    f"column {asked!r} not found in the header; the file has: "
                    + ", ".join(h.strip() for h in header)
                )
            out[col] = lowered.index(key)
            continue
        out[col] = next((lowered.index(a) for a in ALIASES[col] if a in lowered), None)
    missing = [c for c in REQUIRED_COLUMNS if out[c] is None]
    if missing:
        names = {"user_id": "--user-col", "ts": "--time-col", "event": "--event-col"}
        raise InputError(
            "could not find the "
            + ", ".join(m.replace("ts", "timestamp") for m in missing)
            + " column; name it with "
            + ", ".join(names[m] for m in missing)
            + ". The file has: "
            + ", ".join(h.strip() for h in header)
        )
    return out


def load_csv(
    conn: sqlite3.Connection,
    path: str,
    columns: dict[str, str | None] | None = None,
    *,
    max_rows: int | None = None,
) -> LoadInfo:
    """Stream a CSV event log into the ``events`` table.

    Rows that cannot be used (no user, unreadable timestamp, non-numeric
    value) are skipped and counted. If more than 5% of rows are bad the load
    stops with an error, because the file is probably not what we think it is.
    """
    _check_readable_file(path)
    info = LoadInfo(source=path, kind="csv")
    csv.field_size_limit(MAX_FIELD_BYTES)
    try:
        with open(path, encoding="utf-8-sig", newline="") as fh:
            reader = csv.reader(fh)
            try:
                header = next(reader)
            except StopIteration:
                raise InputError(f"{path} is empty") from None
            pos = _resolve_columns(header, columns or {})
            info.columns = {
                c: (header[i].strip() if i is not None else None) for c, i in pos.items()
            }
            iu, it, ie = pos["user_id"], pos["ts"], pos["event"]
            iv, ix, isg = pos["variant"], pos["value"], pos["segment"]
            width = 1 + max(i for i in pos.values() if i is not None)
            batch: list[tuple] = []
            insert = "INSERT INTO events VALUES (?, ?, ?, ?, ?, ?)"
            for row in reader:
                if not row:
                    continue
                if max_rows is not None and info.rows >= max_rows:
                    raise InputError(f"{path} has more than {max_rows} rows (--max-rows)")
                try:
                    if len(row) < width:
                        raise ValueError("too few columns")
                    user = row[iu].strip()
                    event = row[ie].strip()
                    if not user or not event:
                        raise ValueError("missing user or event")
                    ts = parse_timestamp(row[it])
                    value = None
                    if ix is not None and row[ix].strip():
                        value = float(row[ix])
                        if not math.isfinite(value):
                            raise ValueError("value is not a finite number")
                    variant = row[iv].strip() if iv is not None else ""
                    segment = row[isg].strip() if isg is not None else ""
                except (ValueError, OverflowError) as exc:
                    info.bad_rows += 1
                    if len(info.bad_examples) < 3:
                        info.bad_examples.append(f"line {reader.line_num}: {exc}")
                    continue
                batch.append((user, ts, event, variant or None, value, segment or None))
                info.rows += 1
                if len(batch) >= BATCH:
                    conn.executemany(insert, batch)
                    batch.clear()
            if batch:
                conn.executemany(insert, batch)
    except PermissionError:
        raise InputError(f"permission denied reading {path}") from None
    except UnicodeDecodeError:
        raise InputError(f"{path} is not UTF-8 text; re-save it as UTF-8 CSV") from None
    except csv.Error as exc:
        raise InputError(f"{path} is not a valid CSV file: {exc}") from None
    except OSError as exc:
        raise InputError(f"could not read {path}: {exc.strerror or exc}") from None
    conn.commit()
    total = info.rows + info.bad_rows
    if total == 0:
        raise InputError(f"{path} has a header but no rows")
    if info.rows == 0 or info.bad_rows > MAX_BAD_SHARE * total:
        example = f" (first problem: {info.bad_examples[0]})" if info.bad_examples else ""
        raise InputError(
            f"{info.bad_rows} of {total} rows in {path} could not be read{example}; "
            "check the column names and the timestamp format"
        )
    return info


def create_indexes(conn: sqlite3.Connection) -> None:
    for sql in INDEXES:
        conn.execute(sql)
    conn.execute("ANALYZE")
    conn.commit()


def open_sqlite(path: str) -> tuple[sqlite3.Connection, LoadInfo]:
    """Open an existing SQLite event log read-only and check its shape."""
    _check_readable_file(path)
    uri = Path(path).resolve().as_uri() + "?mode=ro"
    try:
        conn = sqlite3.connect(uri, uri=True)
        cols = {
            r[1].lower(): (r[2] or "").upper() for r in conn.execute("PRAGMA table_info(events)")
        }
    except sqlite3.Error as exc:
        raise InputError(f"could not open {path} as a SQLite database: {exc}") from None
    if not cols:
        raise InputError(f"{path} has no table called 'events' (create one with: abkit load)")
    missing = [c for c in ALL_COLUMNS if c not in cols]
    if missing:
        raise InputError(
            f"the events table in {path} is missing column(s): {', '.join(missing)}; "
            "expected user_id, ts, event, variant, value, segment"
        )
    try:
        rows = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
        bad = conn.execute(
            "SELECT COUNT(*) FROM (SELECT ts FROM events LIMIT 1000) WHERE typeof(ts) <> 'integer'"
        ).fetchone()[0]
    except sqlite3.Error as exc:
        raise InputError(f"could not read the events table in {path}: {exc}") from None
    if bad:
        raise InputError(f"the ts column in {path} must hold whole seconds since 1970 (integers)")
    conn.execute("PRAGMA temp_store = MEMORY")
    return conn, LoadInfo(source=path, kind="sqlite", rows=rows)


def open_log(
    path: str, columns: dict[str, str | None] | None = None, *, max_rows: int | None = None
) -> tuple[sqlite3.Connection, LoadInfo]:
    """Open a CSV or SQLite event log and return a connection ready to query."""
    check_sqlite_version()
    _check_readable_file(path)
    if is_sqlite_file(path):
        conn, info = open_sqlite(path)
    else:
        conn = new_database()
        info = load_csv(conn, path, columns, max_rows=max_rows)
        create_indexes(conn)
    if info.rows == 0:
        raise InputError(f"{path} contains no events")
    return conn, info


def time_range(conn: sqlite3.Connection) -> tuple[int, int]:
    lo, hi = conn.execute("SELECT MIN(ts), MAX(ts) FROM events").fetchone()
    if lo is None:
        raise InputError("the event log is empty")
    return int(lo), int(hi)
