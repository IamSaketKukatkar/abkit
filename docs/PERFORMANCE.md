# Performance

Recorded 2026-12-24 on Apple M5, Darwin 25.6.0, 10 cores; Python 3.12.16, SQLite 3.55.0. Reproduce with `python scripts/bench.py --data-dir data`.

Each query was run three times on an indexed SQLite file made by `abkit load`; the fastest run is shown. 'Events per second' is the number of rows in the log divided by the query time: how much log the query gets through per second. Loading is a one-off cost and is listed separately.

## Real log: Retailrocket (2,756,101 events)

Real data, see docs/REAL_DATA.md for the source and licence. Funnel: view, addtocart, transaction.

| Step | Time | Events per second |
|---|---|---|
| Load CSV into SQLite and build indexes (one-off) | 22.8 s | 120,626 |
| Funnel, 3 steps | 1.57 s | 1,753,228 |
| Funnel, 3 steps within 24 hours | 1.51 s | 1,826,778 |
| Cohort retention, weekly, 8 weeks | 7.60 s | 362,722 |
| Cohort retention, daily, 7 days | 8.41 s | 327,692 |
| DAU / WAU / MAU for every day | 10.47 s | 263,127 |
| Metric tree | 3.98 s | 692,900 |

## Synthetic log (9,928,407 events)

Synthetic, from `abkit simulate --users 1000000 --days 28 --lift 0.03 --seed 11` (534 MB of CSV). Funnel: page_view, add_to_cart, purchase.

| Step | Time | Events per second |
|---|---|---|
| Load CSV into SQLite and build indexes (one-off) | 48.3 s | 205,543 |
| Funnel, 3 steps | 3.28 s | 3,022,509 |
| Funnel, 3 steps within 24 hours | 2.68 s | 3,708,113 |
| Cohort retention, weekly, 8 weeks | 9.39 s | 1,057,478 |
| Cohort retention, daily, 7 days | 14.71 s | 675,092 |
| DAU / WAU / MAU for every day | 31.48 s | 315,351 |
| Metric tree | 3.23 s | 3,071,326 |
| Full `abkit analyze` (3 metrics, guardrail, CUPED, bootstrap, segments) | 66.8 s | 148,593 |

## Reading these numbers

- Loading is the slow part: it is a Python loop that parses every timestamp. The queries themselves run inside SQLite.
- This is one laptop and one run. Other sessions were using the machine at the same time, so treat the numbers as a rough guide, not a benchmark of SQLite.
- SQLite is a single-file, single-machine database. For billions of events the same SQL belongs in a warehouse; the query text in `abkit/metrics.py` is standard apart from integer division for day numbers.

