"""Measure how fast the SQL metrics run on multi-million-row event logs.

    python scripts/real_data.py --data-dir data      # downloads Retailrocket first
    python scripts/bench.py --data-dir data

Two logs are timed: the real Retailrocket log (2.76 million events) and a
synthetic log from `abkit simulate` (1,000,000 users). Each query is run
three times and the fastest time is reported. Writes docs/PERFORMANCE.md.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sqlite3
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from abkit import decision, events, experiment, metrics, simulate  # noqa: E402


def best_of(fn, repeats: int = 3) -> float:
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return min(times)


def load(csv_path: Path, db_path: Path, columns: dict) -> tuple[float, int]:
    if db_path.exists():
        db_path.unlink()
    t = time.perf_counter()
    conn = events.new_database(str(db_path))
    info = events.load_csv(conn, str(csv_path), columns)
    events.create_indexes(conn)
    conn.close()
    return time.perf_counter() - t, info.rows


def time_queries(db_path: Path, steps: list[str], tree_event: str) -> dict:
    conn, info = events.open_sqlite(str(db_path))
    start, end = events.time_range(conn)
    end += 1
    out = {
        "funnel": best_of(lambda: metrics.funnel(conn, steps, start, end)),
        "funnel_24h": best_of(lambda: metrics.funnel(conn, steps, start, end, 86400)),
        "retention_weekly": best_of(lambda: metrics.retention(conn, start, end, "week", 8)),
        "retention_daily": best_of(lambda: metrics.retention(conn, start, end, "day", 7)),
        "active_users": best_of(lambda: metrics.active_users(conn, start, end, 28)),
        "metric_tree": best_of(lambda: metrics.metric_tree(conn, tree_event, start, end)),
    }
    conn.close()
    return {"rows": info.rows, "seconds": out}


def machine() -> str:
    chip = platform.processor() or platform.machine()
    if sys.platform == "darwin":
        try:
            chip = (
                subprocess.run(  # fixed argument list, no shell
                    ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=False,
                ).stdout.strip()
                or chip
            )
        except OSError:
            pass
    return f"{chip}, {platform.system()} {platform.release()}, {os.cpu_count()} cores"


def render(r: dict) -> str:
    m = r["meta"]
    L = [
        "# Performance",
        "",
        f"Recorded {m['date']} on {m['machine']}; Python {m['python']}, SQLite {m['sqlite']}. "
        "Reproduce with `python scripts/bench.py --data-dir data`.",
        "",
        "Each query was run three times on an indexed SQLite file made by `abkit load`; the "
        "fastest run is shown. 'Events per second' is the number of rows in the log divided "
        "by the query time: how much log the query gets through per second. Loading is a "
        "one-off cost and is listed separately.",
        "",
    ]
    names = {
        "funnel": "Funnel, 3 steps",
        "funnel_24h": "Funnel, 3 steps within 24 hours",
        "retention_weekly": "Cohort retention, weekly, 8 weeks",
        "retention_daily": "Cohort retention, daily, 7 days",
        "active_users": "DAU / WAU / MAU for every day",
        "metric_tree": "Metric tree",
    }
    for key, title in (("retailrocket", "Real log: Retailrocket"), ("synthetic", "Synthetic log")):
        b = r.get(key)
        if not b:
            continue
        L += [
            f"## {title} ({b['rows']:,} events)",
            "",
            b["about"],
            "",
            "| Step | Time | Events per second |",
            "|---|---|---|",
            f"| Load CSV into SQLite and build indexes (one-off) | {b['load_seconds']:.1f} s | {b['rows'] / b['load_seconds']:,.0f} |",
        ]
        for k, label in names.items():
            s = b["seconds"][k]
            L.append(f"| {label} | {s:.2f} s | {b['rows'] / s:,.0f} |")
        if "analyze_seconds" in b:
            L.append(
                f"| Full `abkit analyze` (3 metrics, guardrail, CUPED, bootstrap, segments) | {b['analyze_seconds']:.1f} s | {b['rows'] / b['analyze_seconds']:,.0f} |"
            )
        L.append("")
    L += [
        "## Reading these numbers",
        "",
        "- Loading is the slow part: it is a Python loop that parses every timestamp. The "
        "queries themselves run inside SQLite.",
        "- This is one laptop and one run. Other sessions were using the machine at the same "
        "time, so treat the numbers as a rough guide, not a benchmark of SQLite.",
        "- SQLite is a single-file, single-machine database. For billions of events the same "
        "SQL belongs in a warehouse; the query text in `abkit/metrics.py` is standard apart "
        "from integer division for day numbers.",
        "",
    ]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--synthetic-users", type=int, default=1_000_000)
    args = ap.parse_args()
    data = Path(args.data_dir)
    results: dict = {
        "meta": {
            "date": date.today().isoformat(),
            "machine": machine(),
            "python": platform.python_version(),
            "sqlite": sqlite3.sqlite_version,
        }
    }
    rr_csv = data / "retailrocket" / "events.csv"
    if rr_csv.exists():
        db = data / "retailrocket" / "bench.db"
        secs, rows = load(rr_csv, db, {"user_id": "visitorid"})
        results["retailrocket"] = time_queries(
            db, ["view", "addtocart", "transaction"], "transaction"
        )
        results["retailrocket"] |= {
            "load_seconds": secs,
            "about": "Real data, see docs/REAL_DATA.md for the source and licence. "
            "Funnel: view, addtocart, transaction.",
        }
        db.unlink()
        print("retailrocket done", flush=True)
    if args.synthetic_users:
        folder = data / "synthetic"
        folder.mkdir(parents=True, exist_ok=True)
        csv_path, db = folder / "events.csv", folder / "events.db"
        cfg = simulate.SimConfig(users=args.synthetic_users, days=28, lift=0.03, seed=11)
        t = time.perf_counter()
        simulate.write_csv(cfg, str(csv_path))
        gen = time.perf_counter() - t
        secs, rows = load(csv_path, db, {})
        results["synthetic"] = time_queries(
            db, ["page_view", "add_to_cart", "purchase"], "purchase"
        )
        conn, info = events.open_sqlite(str(db))
        t = time.perf_counter()
        res = experiment.analyze(
            conn,
            info,
            experiment.Config(
                conversions=["purchase"],
                revenues=["purchase"],
                ratios=[("click", "page_view")],
                guardrail_events=[("add_to_cart", "down")],
                cuped=True,
                segments=True,
                mde=0.03,
            ),
        )
        verdict = decision.decide(res)
        results["synthetic"] |= {
            "analyze_seconds": time.perf_counter() - t,
            "analyze_verdict": verdict["headline"],
            "load_seconds": secs,
            "generate_seconds": gen,
            "csv_bytes": csv_path.stat().st_size,
            "about": f"Synthetic, from `abkit simulate --users {args.synthetic_users} --days 28 "
            f"--lift 0.03 --seed 11` ({csv_path.stat().st_size / 1e6:,.0f} MB of CSV). "
            "Funnel: page_view, add_to_cart, purchase.",
        }
        conn.close()
        db.unlink()
        csv_path.unlink()
    (ROOT / "docs" / "PERFORMANCE.md").write_text(render(results) + "\n", encoding="utf-8")
    (ROOT / "docs" / "performance.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
    print(render(results))


if __name__ == "__main__":
    main()
