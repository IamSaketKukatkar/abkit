# Changelog

## 0.1.0 (2026-12-24)

First version.

- `abkit analyze`: conversion, revenue-per-user, count and ratio metrics from a raw
  event log (CSV or SQLite), with a plain-English decision: Ship, Do not ship, or
  Keep running with the number of days still needed.
- Tests: two-proportion z-test, Welch's t-test, percentile bootstrap, delta-method
  ratio metric, relative lift with an interval.
- Guardrails: sample ratio mismatch, always-valid p-values for peeking (mSPRT),
  Bonferroni and Benjamini-Hochberg corrections, novelty and primacy check,
  Simpson's paradox warning, minimum sample warnings, winsorising, CUPED.
- `abkit plan`: sample size, duration, power and minimum detectable effect.
- Product metrics in SQL: `funnel`, `retention`, `active` (DAU/WAU/MAU), `tree`.
- Reports: terminal, JSON, Markdown, and a self-contained HTML page with charts.
- `--fail-on` gate for scripts and CI.
- Normal, Student's t and chi-square distributions written from scratch and checked
  against SciPy and statsmodels (see docs/ACCURACY.md).
