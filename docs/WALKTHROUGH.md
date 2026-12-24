# Walkthrough

A guided tour of the code for someone who wants to understand it or be asked about it. It goes file by file, bottom layer first, and ends with five interview questions and honest answers.

## The shape of the whole thing

```
CSV or SQLite file
      |
  events.py        read the log into one SQLite table: events(user_id, ts, event, variant, value, segment)
      |
      +-- metrics.py      funnel, retention, active users, metric tree   (SQL)   -> report.py
      |
      +-- experiment.py   one number per user per metric, then:
              stats.py        compare the two groups
              guardrails.py   SRM, corrections, winsorising, CUPED, Simpson, novelty
              sequential.py   peeking-safe p-value for each day
              power.py        how big the test needed to be
              dist.py         the probability distributions underneath all of it
                  |
              decision.py     Ship / Do not ship / Keep running, with reasons
                  |
              report.py, html.py    terminal, Markdown, HTML
```

`cli.py` is the only file that reads command-line arguments or prints. Everything else is ordinary functions that take values and return values, which is what makes it testable.

## abkit/dist.py: the distributions

Every p-value and interval comes from one of three bell-shaped families. This file computes them with nothing but `math`.

- **Normal.** `norm_cdf` and `norm_sf` (the upper tail, which is what a p-value is) use the standard library's `math.erfc`. Using the tail function directly matters: `1 - cdf` would round to zero for strong results, while `norm_sf(38)` still returns a correct value of about 3e-316. `norm_ppf` (the inverse: "which z leaves 2.5% in the tail?") starts from Peter Acklam's rational approximation and polishes it with two steps of Halley's method, a faster cousin of Newton's method.
- **Chi-square.** A chi-square probability is a regularised incomplete gamma function. `gamma_p` and `gamma_q` compute it the textbook way: a power series when x is small relative to the shape, a continued fraction (modified Lentz method) otherwise. For large shapes the leading factor is computed with a Stirling-series correction (`_log_gamma_prefactor`) because subtracting two huge logarithms loses digits.
- **Student's t.** A t probability is a regularised incomplete beta function, computed by `_beta_contfrac`. The fiddly part is precision: for large degrees of freedom the function is evaluated very close to 1, so the code carries both `x` and `1 - x` separately and uses `log1p`. `t_sf` chooses between two equivalent formulas depending on whether t is in the middle or the tail, so that it never subtracts two nearly equal numbers.
- **Inverses.** `t_isf`, `chi2_isf` and friends have no formula. `_solve_decreasing` finds the answer by Newton's method kept inside a bracket, falling back to bisection on a log scale when Newton misbehaves. It stops after at most 100 steps.

How do I know it is right? `tests/fixtures/reference.json` holds values from SciPy; `accuracy.py` compares all of them. See ACCURACY.md.

## abkit/stats.py: comparing two groups

All tests return the same `Comparison` record: the two means, the difference, its 95% interval, the relative lift with its own interval, the test statistic and the p-value.

- `two_proportion_ztest(conv_a, n_a, conv_b, n_b)`: for conversion rates. The p-value uses the pooled rate (under "no difference" both groups share one rate); the interval uses each group's own rate. This is the same convention as statsmodels.
- `welch_ttest` / `welch_from_stats`: for averages such as revenue per user. Welch's version does not assume the two groups have the same spread, and its degrees of freedom come from the Welch-Satterthwaite formula.
- `relative_lift`: turns "B is 0.8 points higher" into "+7.9%" with an interval. The lift is a ratio of two noisy averages, so its uncertainty comes from the delta method, not from dividing the interval ends by the control mean (which would ignore the noise in the control mean).
- `bootstrap_diff`: a second opinion for skewed metrics. Resample users with replacement 2,000 times and read the interval off the results. Because most users have a revenue of zero, `_Resampler` does not resample the zeros one by one: it draws *how many* non-zero users a resample contains (`binomial_draw`, exact) and then resamples only those. Same distribution, far less work.
- `ratio_mean_var` and `delta_ratio_test`: for metrics like clicks per page view. The unit that was randomised is the user, so the variance has to be built from per-user totals, including the covariance between a user's clicks and page views.
- `linear_regression`: a straight-line fit with a t-test on the slope, used by the novelty check.
- `percentile`: linear interpolation, the same rule as NumPy's default.

## abkit/power.py: planning

- `power_proportions`, `sample_size_proportions`, `mde_proportions`: for conversion rates. Power answers "if the true rates are p_a and p_b and I have n users, how often will the test come out significant?" Sample size inverts that with the standard closed form; the minimum detectable effect is found by bisection.
- `power_means`, `sample_size_means`, `mde_means`: the same for averages, given a standard deviation.
- `plan_experiment`: wraps them for the CLI: takes a baseline, a relative change, a traffic split and optional daily traffic, and returns users per group, days, and days rounded up to whole weeks.

## abkit/sequential.py: the peeking problem

The method is the mixture sequential probability ratio test (mSPRT) from Johari, Koomen, Pekelis and Walsh (2017).

The idea in plain words: instead of asking "is the difference zero?" against one specific alternative, average the evidence over a whole spread of plausible effect sizes (a normal distribution with standard deviation `tau`). That average, `msprt_lambda`, is a number that under "no difference" behaves like a fair bet: it starts at 1 and has no tendency to grow. A fair bet rarely reaches 20 times its stake, so "lambda reached 20" is as surprising as "p < 0.05", *no matter when or how often you check*.

- `msprt_lambda(diff, var_diff, tau)`: the closed form. With equal group sizes it is exactly the paper's equation 12 (binary data) and equation 11 (normal data); a test types those equations out literally and compares.
- `msprt_path(looks, tau, alpha)`: walks through the daily snapshots. The always-valid p-value on each day is the smallest value of `1 / lambda` seen so far, so it can only go down. The matching interval can only shrink.
- `msprt_interval`: the set of effect sizes the test would not reject.
- `bernoulli_look` / `moments_look`: build a snapshot from counts or from running sums.

`tau` is set to the size of effect you said you care about (`--mde` times the baseline).

## abkit/guardrails.py: the checks

- `srm_check(observed, ratios, threshold)`: chi-square test of the user counts against the planned split. Returns `ok`, `watch` (p < 0.01) or `fail` (p < 0.0005).
- `bonferroni`, `benjamini_hochberg`: adjusted p-values. Bonferroni multiplies by the number of tests. Benjamini-Hochberg sorts the p-values, multiplies the k-th smallest by m/k, and makes the result non-decreasing; it controls the share of false discoveries rather than the chance of any, so it gives up less power.
- `winsorize(a, b, pct)`: finds one cap from both groups pooled and applies it to both. A cap chosen per group would itself bias the comparison.
- `cuped(y_a, x_a, y_b, x_b)`: computes theta = cov(x, y) / var(x) on the pooled, group-centred data, subtracts theta times (x minus its overall mean) from every y, and runs Welch's test on the result. Reports the measured variance reduction and the unadjusted result alongside.
- `simpson_check(segments)`: compares the pooled difference with a stratified one (each segment's difference weighted by the segment's size). Flags a `reversal` when every segment points one way and the total the other, and a `mix_shift` when the two summaries have opposite signs.
- `novelty_check(daily_lifts)`: fits a line through the per-day lifts and tests the slope.
- `sample_warnings`: plain thresholds for tiny samples.

## abkit/events.py: reading the log

- `load_csv`: reads with the `csv` module as UTF-8 (a byte-order mark is tolerated), matches the header against known column names, parses each row and inserts in batches of 50,000 with bound parameters. Bad rows are skipped and counted with the first few reasons kept; more than 5% bad, or none good, is an error.
- `parse_timestamp`: Unix seconds, Unix milliseconds, or ISO 8601 with or without a zone.
- `open_sqlite`: opens an existing database read-only (SQLite URI `mode=ro`) and checks it has the right table and columns.
- `open_log`: picks CSV or SQLite by looking at the first 16 bytes of the file, after checking that the path exists, is a file and is readable, so the user gets a sentence rather than a traceback.
- `InputError`: the one exception type for "the input is wrong"; the CLI turns it into exit code 2.

## abkit/metrics.py: the product metrics

Each function builds a query, runs it with named parameters, and returns small records.

- `funnel_sql(n)` / `funnel`: a chain of common table expressions, one per step. Step k joins the users who reached step k-1 to their earliest step-k event that happened after it. Event names are parameters (`:e1`, `:e2`, ...); the only thing built into the text is the step *number*, which comes from `range`, never from input. The median time uses `ROW_NUMBER()` because SQLite has no median function.
- `retention`: the self-join in the README, plus a separate query for cohort sizes. Cells beyond the end of the data are `None`, not zero.
- `active_users`: the running-total query in the README. The trick is that a user active on day 3 and day 5 should count in the weekly number from day 3 to day 11, not twice; `LEAD()` gives each active day the user's next active day so each day's contribution ends where the next begins.
- `metric_tree` / `tree_change`: total = active users x share who converted x events per converter (x average value, when values exist). `tree_change` splits the change between two periods across the factors using logarithms, so the shares add up to 100%.

## abkit/experiment.py: running an experiment analysis

`analyze(conn, info, cfg)` is the longest function in the project because it is the recipe:

1. Find the window and the two groups (`_pick_groups` recognises names like `control`, `a` or `baseline`; otherwise the alphabetically first name is the control, and `--control` / `--treatment` override it).
2. Build a temporary table `assigned` with each user's group, number of distinct groups, and first exposure time. Users with two groups are excluded.
3. Run the SRM check.
4. For each event a metric needs, `_EventData` loads per-user, per-day counts and sums, counting only events from the user's exposure onward.
5. Build each metric: conversion (0/1 per user), revenue (sum of value), count, or ratio. Apply winsorising and CUPED when asked; run the bootstrap for value metrics.
6. Adjust the secondary metrics' p-values.
7. Rebuild the primary metric as it stood at the end of each day (`_daily_looks`) and pass that to the mSPRT; also record the ordinary p-value on each day to show when naive peeking would have stopped.
8. Compute the required sample size for the stated MDE, the progress so far, and the days still needed at the observed rate of new users.
9. Optionally break the primary metric down by segment and run the Simpson check.

The result is a plain dictionary, already safe to dump as JSON.

## abkit/decision.py: the verdict

`decide(result)` applies the rules listed in the README in a fixed order and writes the reasons and caveats as sentences. `gate_failures` evaluates the `--fail-on` conditions. The formatting helpers (`pct`, `num`, `pval`) live here so every output format shows identical numbers.

## abkit/report.py and abkit/html.py: output

`report.py` renders aligned text tables and Markdown tables from the same row-building functions, so the two cannot drift apart. `html.py` builds one page: every dynamic value goes through `html.escape`, charts are SVG elements built from numbers only, and the Content-Security-Policy allows nothing but the one inline stylesheet, identified by its SHA-256 hash. There is no JavaScript at all. Tables sit in a scrolling wrapper so the page does not overflow on a phone.

## abkit/simulate.py: synthetic logs

`rows(cfg)` generates a seeded event log with a known truth: a base conversion rate, a chosen lift applied to exactly one step, optional lost treatment users (to trigger SRM) and an optional novelty effect that fades. It exists for demos, tests and the simulation study. Its output is always labelled synthetic.

## abkit/accuracy.py

`compare(reference)` recomputes every saved SciPy / statsmodels value with abkit and returns, per quantity, how many values were compared and the largest absolute and relative difference. The tests assert on it and `scripts/accuracy_table.py` prints it.

## abkit/cli.py

`build_parser` defines the subcommands. Every numeric flag has a small validating function (`open_unit` for probabilities, `positive_float`, `int_range`, ...) so a bad value is rejected by argparse with exit code 2 before any work starts. `write_output` writes report files atomically (temporary file, then rename) and treats `-` as standard output. `main` catches `InputError` and `StatsError` (file-system errors are converted to `InputError` where they happen) and prints one line; Ctrl-C exits 130.

## scripts/

- `make_reference_fixtures.py`: the only code that imports SciPy and statsmodels. Run once in a separate environment; writes `tests/fixtures/reference.json` with the library versions.
- `accuracy_table.py`: writes docs/ACCURACY.md.
- `simulation_study.py`: the A/A, power, CUPED, ratio, multiple-comparison and SRM simulations; writes docs/SIMULATIONS.md.
- `fetch.py`: a careful downloader: https only, an allow-list of hosts, redirects re-checked, a timeout, at most four tries with backoff, `Retry-After` honoured, a size cap, and a SHA-256 check before the file is accepted.
- `real_data.py`: downloads the public datasets and writes docs/REAL_DATA.md.
- `bench.py`: times the queries; writes docs/PERFORMANCE.md.

## tests/

The suite runs offline in a few seconds. `test_dist.py` and `test_stats.py` check against the saved reference values and known textbook numbers. `test_sequential_guardrails.py` includes the paper's formulas typed out literally, a small peeking simulation, the real Cookie Cats split and the real Berkeley admissions table. `test_events.py` covers the awkward inputs: empty files, Windows line endings, byte-order marks, emoji, bad rows, unreadable files, wrong databases. `test_metrics.py` checks each query against hand-worked examples and a brute-force count. `test_experiment.py` builds logs where the right answer is known and checks each verdict. `test_report_html.py` feeds in event names like `<script>` and checks nothing escapes. `test_cli.py` checks exit codes and messages. `test_fetch.py` tests the downloader against a fake network.

## Five interview questions, with honest answers

**1. Why did you write the statistics yourself instead of using SciPy?**
Two reasons, and one admission. I wanted a tool that installs with nothing else, and I wanted to understand what a p-value is made of rather than call a function. Writing the t-distribution taught me more about numerical precision than I expected: my first version lost most of its digits in the tails because it subtracted two nearly equal numbers. The admission: in a real job I would use SciPy. It is better tested than anything I can write. That is why the project treats SciPy as the judge: 32,588 saved values, and a published table showing where I agree to 15 digits and where only to 10.

**2. What is the peeking problem, and what does your fix cost?**
A p-value under 0.05 is supposed to be wrong 5% of the time when nothing changed, but that promise is for looking once. If you check every day and stop the first time it dips under 0.05, you are taking the best of many tries. In my simulation that gave 21.7% false winners over 14 days. The fix I implemented, the mSPRT, gives a p-value that is valid at every look. The cost is power: at the planned sample size it found about 48% of real effects where the ordinary test found 80%. So the tool does not use it as the main test. It uses it only as permission to stop early, and switches to the ordinary test once the planned sample size is reached. I also measured that it is quite conservative (under 1% false positives), which means a better-tuned method would stop sooner.

**3. Your tool says "Ship". When would you not trust it?**
When the assumptions behind it are false and the data cannot show that. If users influence each other (a marketplace, a referral feature), or randomisation was by session rather than by user, the arithmetic is still performed and is wrong. When the metric is a poor stand-in for what the business wants. When the experiment ran for less than a full weekly cycle. And the decision rules are deliberately simple: they do not know the cost of the change, or that a +0.1% reliable lift may not be worth maintaining. I would present the output as the starting point of a decision, with its caveats, not as the decision.

**4. Explain CUPED to someone who is not technical. Did it work?**
Some customers are just big spenders, whichever version they see. That makes the two groups noisy to compare. If I know what each customer did *before* the test, I can compare how much each one changed relative to what I would have expected from them, instead of comparing raw totals. Same answer on average, less noise, so a shorter test. Did it work: it depends entirely on how well the past predicts the future. In simulation the reduction matched theory, up to 81%. In my demo data it removed 29% of the variance for page views and about 1% for purchase conversion, because in that synthetic log past purchases say little about future ones. The tool reports the measured number instead of promising one.

**5. What was the hardest bug?**
Two candidates. The first: the t-distribution was accurate to 13 digits for small samples and only about 9 for a million degrees of freedom. The cause was computing `log(x)` for an x within 1e-7 of 1, where the input itself has already lost the information. The fix was to carry `1 - x` as its own variable through the whole calculation and use `log1p`. It still only reaches 10 digits there, and the accuracy table says so. The second: the inverse chi-square function returned an answer wrong by twenty orders of magnitude for very small probabilities with few degrees of freedom, because Newton's method started from a poor first guess and ran off. Every ordinary case passed. I only found it because the reference grid deliberately included extreme corners. The fix was a better starting point from the series expansion and a fallback to bisection on a log scale. The habit I would take to a job: test against an independent, trusted answer over a grid that includes the ugly cases, and for the SQL, write the slow obvious version first (the active-users query is tested against a brute-force count) and make the clever version agree with it.
