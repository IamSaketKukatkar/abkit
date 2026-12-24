# abkit

![CI](https://github.com/IamSaketKukatkar/abkit/actions/workflows/ci.yml/badge.svg)

**Give it a raw event log and it tells you, in plain English, whether to ship an A/B test, and it refuses to let you fool yourself on the way.**

```
DECISION: Do not ship

  Why:
  - Conversion to 'retained_d7': 19.02% in control, 18.20% in treatment (-4.3% relative,
    95% interval -6.9% to -1.7%, p = 0.0016).
  - The experiment reached its planned size (27,241 users in control for a 5.0% minimum
    detectable effect), so the ordinary test can be read once, now.
  - The treatment is reliably worse (p = 0.0016, below 0.05).

  Caveats:
  - The split is slightly off: 44,700 users in gate_30 and 45,489 in gate_40 (planned
    50.0% / 50.0%, chi-square p = 0.0086). ...
```

That is abkit on a real mobile-game experiment with 90,189 players (Cookie Cats, details below). It is a command-line tool with no dependencies: Python's standard library and SQLite, nothing else.

**Headline result.** Every statistical function is written from scratch and agrees with SciPy and statsmodels to at least 10 significant digits across 32,588 reference values (one documented exception). In 10,000 simulated experiments where nothing changed, checking the p-value every day for two weeks and stopping at the first "significant" day declared a winner 21.7% of the time; looking once did so 5.1% of the time, and abkit's peeking-safe p-value 0.3% of the time.

## Why this exists

Most A/B test write-ups are one number ("+8% conversion, p = 0.03") and most of the ways that number can be wrong are invisible in it: the split was broken, someone stopped the test the first day it looked good, one customer spent a fortune, twenty metrics were checked and one was reported. Experimentation teams at large companies have platforms that catch these. A small team with a CSV export and a spreadsheet does not.

abkit is that set of checks in one command. It is built for the person who has to make the call, a product manager or analyst, not for a statistician: the output is a decision, the reasons, and the caveats, in sentences.

It also answers the everyday product questions with SQL you can read and copy: funnels, cohort retention, daily/weekly/monthly active users, and a metric tree.

## Quick start

```bash
git clone https://github.com/IamSaketKukatkar/abkit.git
cd abkit
python -m venv .venv && . .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e .

# No data yet? Make a synthetic log where the truth is known (a real +10% lift).
abkit simulate --out demo.csv --users 60000 --lift 0.10 --seed 7

# Analyse it.
abkit analyze demo.csv --conversion purchase --revenue purchase \
    --guardrail add_to_cart:down --cuped --segments --html report.html

# Plan an experiment before running it.
abkit plan --baseline 0.10 --mde 0.05 --daily-users 5000

# Product metrics.
abkit funnel demo.csv --steps page_view,add_to_cart,purchase
abkit retention demo.csv --period day --periods 7
abkit active demo.csv
abkit tree demo.csv --event purchase
```

### What the event log looks like

A CSV with a header row. Three columns are required; the rest are optional.

| Column | Required | Meaning |
|---|---|---|
| `user_id` | yes | who did it |
| `timestamp` | yes | when: ISO 8601 (`2026-03-01T09:30:00Z`) or Unix seconds / milliseconds. Times without a zone are read as UTC. |
| `event` | yes | what happened: `page_view`, `purchase`, ... |
| `variant` | for `analyze` | the experiment group, e.g. `control` / `treatment`. A user's first row with a variant is when they entered the experiment. |
| `value` | no | a number attached to the event, e.g. order amount |
| `segment` | no | e.g. `mobile` / `desktop`, for `--segments` |

Common other names (`visitorid`, `event_type`, `price`, `group`, ...) are recognised, or name them yourself with `--user-col`, `--time-col` and so on. For big logs, `abkit load events.csv --db events.db` converts once to an indexed SQLite file that every command accepts in place of the CSV.

## A real example

**Data.** Cookie Cats, a mobile puzzle game by Tactile Entertainment. The experiment moved the first forced-wait "gate" from level 30 (control) to level 40 (treatment) and recorded, for 90,189 players, whether they came back 1 and 7 days after installing and how many rounds they played. Source and licence are in [docs/REAL_DATA.md](docs/REAL_DATA.md); the file is downloaded by a script over https and is not committed here because its licence is not stated.

**Run on 2026-12-24** (Apple M5 laptop, macOS, Python 3.12.16) with `python scripts/real_data.py --data-dir data`:

```
abkit 0.1.0  A/B test report
Input: cookie_cats/events.csv (converted from cookie_cats.csv) (233,318 events)
Window: the log has no usable timestamps (--no-time)
Groups: control = gate_30 (44,700 users), treatment = gate_40 (45,489 users)

DECISION: Do not ship

  Why:
  - Conversion to 'retained_d7': 19.02% in control, 18.20% in treatment (-4.3% relative,
    95% interval -6.9% to -1.7%, p = 0.0016).
  - The experiment reached its planned size (27,241 users in control for a 5.0% minimum
    detectable effect), so the ordinary test can be read once, now.
  - The treatment is reliably worse (p = 0.0016, below 0.05).

  Caveats:
  - The split is slightly off: 44,700 users in gate_30 and 45,489 in gate_40 (planned
    50.0% / 50.0%, chi-square p = 0.0086). That is below the usual alarm level but worth
    a look at how users were assigned and logged.
  - The log has no usable timestamps (--no-time), so the day-by-day checks (peeking-safe
    p-value, novelty, duration) were skipped.

Checks
Check                Status   Detail
-------------------  -------  ------------------------------------------------------------------------
Sample ratio (SRM)   WATCH    44,700 vs 45,489 users; planned 50%/50%; p = 0.0086
Planned sample size  REACHED  44,700 of 27,241 users per group for a 5.0% effect; detectable now: 3.9%

Metrics
Metric                        Role       Control  Treatment  Lift   95% interval    p       p (BH)  Method
----------------------------  ---------  -------  ---------  -----  --------------  ------  ------  ---------------------
Conversion to 'retained_d7'   primary    19.02%   18.20%     -4.3%  -6.9% to -1.7%  0.0016  -       two-proportion z-test
Conversion to 'retained_d1'   secondary  44.82%   44.23%     -1.3%  -2.8% to +0.1%  0.0744  0.1488  two-proportion z-test
Value per user from 'rounds'  secondary  49.14    48.85      -0.6%  -2.8% to +1.7%  0.6152  0.6152  Welch's t-test
```

**Compared with the published analysis.** The well-known DataCamp project on this dataset reaches the same recommendation (keep the gate at level 30) and the same retention figures to six decimals (0.190201 vs 0.182000 for day 7). abkit differs in three honest ways: it reports a p-value and interval where the notebook reads a bootstrap share as a probability; it flags the uneven split (44,700 vs 45,489), which the notebook does not check; and it corrects the secondary metrics for multiple comparisons. It also shows why the "rounds played" metric needs care: one player logged 49,854 rounds, the next highest 2,961. The full comparison table is in [docs/REAL_DATA.md](docs/REAL_DATA.md).

The same document runs the product metrics on a real e-commerce log (Retailrocket, 2,756,101 events): 2.35% of viewers add to cart, 30.2% of those buy, 3.3% of new visitors return the following week.

A full report on synthetic data, including the charts, is in [examples/demo_report.html](examples/demo_report.html) (also as [Markdown](examples/demo_report.md) and [text](examples/demo_report.txt)).

## Ten mistakes this tool stops you making

Every number below is from a run recorded in [docs/SIMULATIONS.md](docs/SIMULATIONS.md) or [docs/REAL_DATA.md](docs/REAL_DATA.md).

**1. Trusting a test whose split is broken.**
You planned 50/50 and got 821,588 vs 815,482 users. That looks close. It is not: a gap that size happens by chance about twice in a million experiments (p = 1.8e-06). Something other than the coin flip, a redirect that loses slow connections, a bot filter, a logging bug, decided who is in which group, and it probably moved your metric too. This is called a sample ratio mismatch (SRM). abkit checks it first and, if it fails, refuses to give a ship decision at all. *Try it: `abkit srm 821588 815482`.*

**2. Checking every day and stopping when it looks good.**
A p-value below 0.05 is meant to be wrong 1 time in 20 when nothing changed, *if you look once*. Look every day for 14 days and stop at the first good-looking day, and in the simulation you declare a false winner 21.7% of the time (27.6% over 28 days). abkit reports a second, "always-valid" p-value that stays honest however often you look (0.3% false winners in the same simulation), and only that one is allowed to end a test early.

**3. Running a test that was never big enough.**
A 5% relative lift on a 10% conversion rate needs 57,763 users per group to be found 80% of the time. With a tenth of that you will usually see "no significant difference" and wrongly conclude the idea does not work. `abkit plan` gives the number before you start; `abkit analyze` says "Keep running: N more days at current traffic" instead of "no effect" when the test is simply too small.

**4. Measuring twenty things and reporting the one that moved.**
With 20 metrics and no real effect, at least one looks "significant" 65.3% of the time. abkit makes you name one primary metric and corrects the rest (Benjamini-Hochberg and Bonferroni), which brought that 65.3% down to 5.7% and 5.5%.

**5. Slicing by segment until something is significant.**
"It works for desktop users in Germany" is the same mistake as number 4 with segments instead of metrics. Segment p-values are corrected for the number of segments, and the report says "treat segment findings as ideas to test, not results" when one only survives uncorrected.

**6. Counting page views as if they were people.**
Click-through rate is clicks divided by page views, but you randomised users, and one user's 40 page views are not 40 independent coin flips. Treating them that way gave false winners 11.9% of the time in the simulation. abkit uses the delta method with the user as the unit: 5.4%.

**7. Letting one whale decide the result.**
In the Cookie Cats data one player logged 49,854 game rounds; the next highest logged 2,961. Uncapped, treatment looks 2.2% lower on rounds; capped at the 99th percentile, 0.6%. Neither is reliable, but the size of a "result" should not hang on one person. `--winsorize 99` caps extreme values in both groups with the same rule, and the report always shows the uncapped number next to it.

**8. Mistaking curiosity for a lasting effect.**
People click a new button because it is new. abkit computes the lift for each day and tests whether it is shrinking (novelty) or growing (primacy), and warns that the long-run effect may differ from the average.

**9. Being fooled by the mix (Simpson's paradox).**
At UC Berkeley in 1973, 44.5% of men and 30.4% of women who applied to the six largest departments were admitted. Yet women had the higher admission rate in 4 of the 6 departments: they had applied more to the departments that reject most people. An experiment where treatment has more mobile users than control can show the same illusion. With `--segments`, abkit compares the overall difference with the one inside segments and warns when they disagree.

**10. Shipping a win that broke something else, or quoting a lift without its range.**
A change that raises purchases and also raises cancellations is not a win. Metrics declared with `--guardrail` block a "Ship" if they get reliably worse. And every lift comes with its interval: "+7.9%" in the demo report is "+2.9% to +12.9%", and the report says so: *plan for less than the headline number.*

Two more that are quieter: abkit warns when a group has fewer than 100 users, fewer than 10 conversions, or less than a full week of data, and it sets aside users who appear in both groups rather than counting them twice.

## The statistics, in plain English

| What | Plain-English meaning | Method |
|---|---|---|
| Conversion rate | did a larger share of users do the thing? | two-proportion z-test |
| Revenue or count per user | is the average per user higher? | Welch's t-test (does not assume equal spread), plus a bootstrap interval as a second opinion |
| Ratio metric (clicks per page view) | a rate whose denominator is not users | delta method |
| Relative lift | "+7.9%" and its range | delta method on the ratio of two averages |
| 95% interval | the range of true effects the data is compatible with | |
| p-value | if nothing really changed, how often would a difference this large appear by luck? | |
| Power | if the change is real, how often would this test notice? | `abkit plan` |
| Minimum detectable effect (MDE) | the smallest change this test is big enough to see | |
| SRM | is the split what you planned? | chi-square test, alarm at p < 0.0005 |
| Always-valid p-value | a p-value you are allowed to peek at | mixture sequential probability ratio test (mSPRT) |
| CUPED | use each user's behaviour *before* the test to cancel out noise | regression adjustment on a pre-period value |

**CUPED in one paragraph.** Some users are simply heavy users. That is noise: it has nothing to do with your change. If you know how active each user was before the experiment, you can subtract the predictable part and compare what is left. abkit reports how much variance this actually removed in your data rather than promising a number: in the demo report it is 29.2% for page views per user but only 1.2% for purchase conversion, because past page views predict future page views well and past purchases predict future purchases poorly. In simulation the measured reduction matched theory (correlation squared) from 9% to 81%, and the false-positive rate stayed at 5%.

**Why trust statistics written from scratch?** Because they are checked, not because they are clever. The normal, Student's t and chi-square distributions (and their inverses) are implemented with standard, documented numerical methods, and every function was compared with SciPy 1.18.1 and statsmodels 0.15.0 on 32,588 values that are saved in the repository. SciPy is not needed to run or test abkit. Summary from [docs/ACCURACY.md](docs/ACCURACY.md):

| Area | Values | Worst-case agreement |
|---|---|---|
| Normal CDF, p-values, inverses | 3,556 | 12 to 13 significant digits |
| Student's t CDF, p-values, inverse | 15,312 | 10 to 11 significant digits |
| Chi-square CDF, p-values, inverses | 2,730 | 11 to 14 significant digits |
| z-test, Welch's t-test, SRM test (statistic, p, interval) | 3,204 | 11 to 16 significant digits |
| Benjamini-Hochberg, Bonferroni | 5,846 | 15 to 16 significant digits |
| Power and sample size, conversion | 800 | 14 to 15 significant digits |
| Power, averages | 400 | 14 significant digits |
| Sample size, averages | 400 | **4 significant digits** (see below) |
| Trend test, percentile, ratio metric, CUPED | 340 | 13 to 15 significant digits |

The one weak row is honest: statsmodels solves the sample-size equation numerically and includes the tiny chance of a significant result in the wrong direction; abkit uses the textbook closed form. The difference is a few users in a hundred thousand.

**Simulation studies** ([docs/SIMULATIONS.md](docs/SIMULATIONS.md), seed 2026, run 2026-12-24):

| Question | Answer |
|---|---|
| A/A tests, look once: how often is a difference declared? | 4.84%, 5.12%, 5.39% for 7, 14, 28 days (10,000 runs each; should be 5%) |
| Same, stopping at the first daily p < 0.05 | 16.0%, 21.7%, 27.6% |
| Same, with the always-valid p-value | 0.03%, 0.34%, 0.86% |
| Does measured power match `abkit plan`? | planned 80.0 / 90.0 / 80.0 / 50.0%, measured 80.0 / 90.3 / 80.7 / 49.1% (4,000 runs each) |
| CUPED variance reduction, theory vs measured | 9 / 25 / 49 / 81% vs 12.1 / 24.3 / 50.4 / 81.1% |

## Product metrics, with the SQL

Every metric is one SQL query on a single `events` table, with values passed as bound parameters (never pasted into the query text). Add `--show-sql` to any of these commands to print the query.

**Funnel**: how many users get through each step, in order, and how long it takes.

```sql
WITH step1 AS (
    SELECT user_id, MIN(ts) AS t1
    FROM events
    WHERE event = :e1 AND ts >= :start AND ts < :end
    GROUP BY user_id
),
step2 AS (
    SELECT s.user_id, s.t1, MIN(e.ts) AS t2
    FROM step1 AS s
    JOIN events AS e
      ON e.user_id = s.user_id
     AND e.event = :e2
     AND e.ts >= s.t1              -- happens after the previous step
     AND e.ts <= s.t1 + :window    -- and within the time limit of step 1
     AND e.ts < :end
    GROUP BY s.user_id
)
SELECT 1 AS step, COUNT(*) AS users, NULL AS median_seconds FROM step1
UNION ALL
SELECT 2, COUNT(*),
       (SELECT AVG(d) FROM (                       -- median with window functions
            SELECT t2 - t1 AS d,
                   ROW_NUMBER() OVER (ORDER BY t2 - t1) AS rn,
                   COUNT(*) OVER () AS n
            FROM step2)
        WHERE rn IN ((n + 1) / 2, (n + 2) / 2))
FROM step2
ORDER BY 1
```

On the real Retailrocket log:

```
Step  Event        Users      Of step 1  Of previous  Drop-off  Median time from step 1
----  -----------  ---------  ---------  -----------  --------  -----------------------
1     view         1,404,179  100.00%    100.00%      -         -
2     addtocart    32,934     2.35%      2.35%        97.65%    3.7 min
3     transaction  9,952      0.71%      30.22%       69.78%    23.5 min
```

**Cohort retention**: of the users first seen in a given day or week, what share came back N periods later? A self-join of each user's first period against every period they were active:

```sql
WITH first_seen AS (
    SELECT user_id, MIN((ts + :shift) / :period) AS cohort
    FROM events
    WHERE ts >= :start AND ts < :end
    GROUP BY user_id
),
active AS (
    SELECT DISTINCT user_id, (ts + :shift) / :period AS period
    FROM events
    WHERE ts >= :start AND ts < :end
)
SELECT f.cohort, a.period - f.cohort AS n, COUNT(*) AS users
FROM first_seen AS f
JOIN active AS a
  ON a.user_id = f.user_id AND a.period >= f.cohort
GROUP BY f.cohort, n
ORDER BY f.cohort, n
```

Cells a cohort is too young to have reached are left blank, not shown as zero, and the "All cohorts" row only averages over cohorts old enough to count.

**DAU / WAU / MAU and stickiness**: the obvious query joins every day to the 28 days before it, which is slow. This one turns each active day into "+1 on this day, -1 when it stops counting" and takes a running total, using `LEAD()` to avoid counting a user twice when their active days overlap:

```sql
WITH daily AS (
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
ORDER BY d
```

The tests check this against a slow brute-force count on random data. Stickiness is DAU divided by MAU: on a typical day, what share of the month's users showed up.

**Metric tree**: a north-star number broken into factors that multiply back to it, so you can see which factor moved.

```
Total 'transaction' events: 22,457
  |--   Active users: 1,407,580
  |-- x Share who did 'transaction': 0.83%
  `-- x 'transaction' events per converting user: 1.92
```

### Speed

Measured 2026-12-24 on an Apple M5 laptop (Python 3.12.16, SQLite 3.55.0), fastest of three runs, on indexed SQLite files. Other programs were using the machine at the time, so read these as a rough guide. Full table: [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

| Log | Funnel (3 steps) | Weekly retention | DAU/WAU/MAU |
|---|---|---|---|
| Retailrocket, real, 2,756,101 events | 1.57 s (1.75 million events/s) | 7.60 s (363,000 events/s) | 10.47 s (263,000 events/s) |
| Synthetic, 9,928,407 events | 3.28 s (3.02 million events/s) | 9.39 s (1.06 million events/s) | 31.48 s (315,000 events/s) |

Loading a CSV is the slow part (120,000 to 205,000 rows per second) because every timestamp is parsed in Python. A full `abkit analyze` on the 9.9-million-event log took 66.8 s.

## How it works

1. **Load.** The CSV is read into a SQLite table (in memory, or a file with `abkit load`). Unreadable rows are skipped and counted; if more than 5% are unreadable the file is refused.
2. **Assign.** Each user's group is the variant on their earliest row that has one. Users seen in both groups are set aside and reported. Only events at or after a user's first exposure count.
3. **Check the split** (SRM) before looking at any metric.
4. **Measure.** One SQL query per event gives per-user totals; the tests run on those. The first metric you name is the primary one; the rest are secondary and get corrected p-values.
5. **Decide**, with fixed rules written down in `abkit/decision.py`:
   - split broken: *Do not trust this result*;
   - a guardrail reliably worse: *Do not ship*;
   - planned sample reached: read the ordinary test once: *Ship* if reliably better, otherwise *Do not ship*;
   - not reached yet: *Ship* or *Do not ship* only if the always-valid p-value is below alpha; otherwise *Keep running: N more days at current traffic*.
6. **Report** as terminal text, `--json`, `--markdown FILE` or `--html FILE`. The HTML page is one self-contained file: no scripts, no external requests, charts drawn as inline SVG.

`--fail-on srm,guardrail,novelty,simpson,underpowered,no-ship` makes the command exit 1 when any listed condition is true, so a pipeline can stop on a broken experiment.

## Design decisions and trade-offs

- **No dependencies.** It installs anywhere Python 3.11 runs and there is nothing to audit. The cost is that the distributions had to be written and verified by hand, which is why the accuracy table exists. In production I would use SciPy.
- **SQLite as the engine.** Funnels and retention are set operations; SQL states them more clearly than Python loops and the same queries carry over to a warehouse. The cost is a load step and one machine.
- **One sequential method, the mSPRT.** It is the method in Johari et al. (2017), it needs no pre-declared number of looks, and it fits in a few dozen lines. The cost is power: at the planned sample size it found 48% of real effects in a case where the ordinary test found 80%, and 64% where the ordinary test found 90%. So abkit uses it only to allow *early* stopping and switches to the ordinary test once the planned sample is reached. Group-sequential designs (O'Brien-Fleming) are more powerful when the looks are scheduled in advance; they are not implemented.
- **A strict SRM alarm (p < 0.0005) with a softer "watch" level (p < 0.01).** The check runs on every experiment, so a 0.05 threshold would cry wolf on one healthy test in twenty (4.8% in simulation, against 0.06%).
- **Rules, not judgement, for the decision.** The verdict is reproducible and easy to argue with. It cannot weigh things only a person knows, such as the cost of the change.
- **HTML with no JavaScript.** The page has a strict Content-Security-Policy and every value from the data is escaped, so an event called `<script>` is displayed, not run. The cost is no hover tooltips; the numbers behind each chart are in tables on the same page.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | finished; no `--fail-on` condition was met |
| 1 | a `--fail-on` condition was met (or `abkit srm --fail` found a mismatch) |
| 2 | usage or input error: a bad flag, a missing or unreadable file, a malformed log. One line on stderr, no traceback. |
| 130 | interrupted with Ctrl-C |

## Limitations

- **Not a replacement for an experimentation platform.** Systems such as Microsoft's ExP or Optimizely assign users, log exposures, run thousands of experiments at once, monitor them continuously and handle interactions between them. abkit analyses one finished or running experiment from a log you give it.
- **No Bayesian analysis.** Everything here is frequentist. There are no posterior probabilities or "chance to beat control".
- **Assumes users were randomised individually and do not affect each other.** Marketplaces, social features and anything with network effects break this; so does randomising by session or by city. abkit cannot detect it.
- **Two groups only.** With three or more variants you choose one pair with `--control` and `--treatment`.
- **The sequential test is conservative and approximate.** For conversion rates it relies on a normal approximation (as the paper does) and its false-positive rate in simulation was well under 5%, which means it stops later than an ideal method would. It runs on the unadjusted metric even when `--cuped` is on, and its tuning value is derived from the measured baseline unless you pass `--baseline`.
- **CUPED uses one covariate**, the same metric in the pre-period, and only helps when the log reaches back before the experiment started.
- **The novelty check is a straight-line trend over daily lifts.** It needs at least 7 days and has little power on small tests. "Stable" means "no trend detected", not "no novelty effect".
- **The Simpson check only sees the one `segment` column** you provide.
- **Days are UTC days.** There is no time-zone or calendar handling; weeks start on Monday.
- **Funnels start from each user's first step-1 event** in the range and require later steps to follow in order. A user who views, leaves, and completes the funnel on a second visit a month later counts unless you set `--window-hours`.
- **Scale.** SQLite on one machine: comfortable up to tens of millions of events (see Speed), not billions. `analyze` holds per-user values in memory.
- **Accuracy edge.** Student's t with around a million degrees of freedom agrees with SciPy to 10 digits rather than 13.
- **The published comparison is one dataset.** Cookie Cats has no timestamps, so the day-by-day checks (peeking, novelty) are demonstrated on synthetic data only. I did not find an open A/B test with both timestamps and a published analysis.

## Project layout

```
abkit/
  dist.py         normal, Student's t, chi-square: CDFs and inverses from scratch
  stats.py        z-test, Welch's t-test, bootstrap, delta method, lift, regression
  power.py        power, sample size, minimum detectable effect, duration
  sequential.py   always-valid p-values (mSPRT)
  guardrails.py   SRM, Bonferroni, Benjamini-Hochberg, winsorising, CUPED, Simpson, novelty
  events.py       reading CSV / SQLite event logs
  metrics.py      funnel, retention, active users, metric tree (the SQL)
  experiment.py   runs the whole experiment analysis
  decision.py     turns the numbers into Ship / Do not ship / Keep running
  report.py       terminal and Markdown output
  html.py         self-contained HTML report with SVG charts
  simulate.py     synthetic event logs with a known truth
  accuracy.py     compares abkit with the saved SciPy / statsmodels values
  cli.py          the command line
scripts/          reproduce the accuracy table, simulations, real-data runs, benchmark
tests/            pytest suite; fixtures/reference.json holds the reference values
docs/             WALKTHROUGH, ACCURACY, SIMULATIONS, REAL_DATA, PERFORMANCE
examples/         a sample report in HTML, Markdown and text
```

[docs/WALKTHROUGH.md](docs/WALKTHROUGH.md) explains every file and the key functions.

## Running the tests

```bash
pip install -e ".[dev]"
ruff check . && ruff format --check .
pytest -q
```

199 tests, about 15 seconds, no network access. CI runs them on Linux, macOS and Windows with Python 3.11, 3.12 and 3.13, plus `pip-audit` and `bandit` in a separate job.

To reproduce the published numbers:

```bash
python scripts/accuracy_table.py             # docs/ACCURACY.md (no SciPy needed)
python scripts/simulation_study.py           # docs/SIMULATIONS.md, a few minutes
python scripts/real_data.py --data-dir data  # downloads about 97 MB, docs/REAL_DATA.md
python scripts/bench.py --data-dir data      # docs/PERFORMANCE.md
```

`scripts/make_reference_fixtures.py` regenerates the reference values and is the only file that needs SciPy and statsmodels; install them in a separate environment.

## References

I opened each of these while building the tool. Where a link did not load for me, that is stated.

- Ron Kohavi, Diane Tang, Ya Xu. *Trustworthy Online Controlled Experiments: A Practical Guide to A/B Testing.* Cambridge University Press, 2020. <https://experimentguide.com/> (the book's site; I used the site and the authors' papers below, not the full book text). Guardrail metrics, SRM, novelty and primacy effects, and the peeking problem are all treated there.
- Alex Deng, Ya Xu, Ron Kohavi, Toby Walker. *Improving the Sensitivity of Online Controlled Experiments by Utilizing Pre-Experiment Data.* WSDM 2013. <https://exp-platform.com/Documents/2013-02-CUPED-ImprovingSensitivityOfControlledExperiments.pdf>. CUPED; `guardrails.cuped` follows its equations 3 to 5. (The ACM page for the paper returned an error; the authors' copy loaded.)
- Aleksander Fabijan and others. *Diagnosing Sample Ratio Mismatch in Online Controlled Experiments.* KDD 2019. <https://exp-platform.com/Documents/2019_KDDFabijanGupchupFuptaOmhoverVermeerDmitriev.pdf>. The chi-square SRM test. The paper gives no numeric alarm level; the p < 0.0005 threshold is from Microsoft's own write-up: <https://www.microsoft.com/en-us/research/articles/diagnosing-sample-ratio-mismatch-in-a-b-testing/>.
- Ramesh Johari, Pete Koomen, Leonid Pekelis, David Walsh. *Peeking at A/B Tests: Why It Matters, and What to Do About It.* KDD 2017. DOI 10.1145/3097983.3097992. The mSPRT formulas in `sequential.py` are its equations 9, 11 and 12. The publisher's page did not load for me; I read the paper from a university library mirror. The longer companion paper, *Always Valid Inference: Bringing Sequential Analysis to A/B Testing*, is at <https://arxiv.org/abs/1512.04922> and did load.
- Yoav Benjamini, Yosef Hochberg. *Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing.* Journal of the Royal Statistical Society B, 57(1), 1995. <https://academic.oup.com/jrsssb/article/57/1/289/7035855>.
- Alex Deng, Ulf Knoblich, Jiannan Lu. *Applying the Delta Method in Metric Analytics: A Practical Guide with Novel Ideas.* KDD 2018. <https://arxiv.org/abs/1803.06336>. Ratio metrics and relative lift; `stats.ratio_mean_var` is its equation 6.
- Ron Kohavi and others. *Seven Rules of Thumb for Web Site Experimenters.* KDD 2014. <https://exp-platform.com/Documents/2014%20experimentersRulesOfThumb.pdf>.
- Microsoft Experimentation Platform. *Deep Dive Into Variance Reduction.* <https://www.microsoft.com/en-us/research/articles/deep-dive-into-variance-reduction/>.
- Data: Cookie Cats (Tactile Entertainment, via a DataCamp project), Retailrocket recommender system dataset (CC BY-NC-SA 4.0 on Kaggle), UCBAdmissions (R datasets). Exact URLs and checksums are in [docs/REAL_DATA.md](docs/REAL_DATA.md).

## Licence

MIT. See [LICENSE](LICENSE).
