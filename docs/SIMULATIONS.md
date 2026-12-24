# Simulation studies

Recorded 2026-12-24 on Darwin arm64 (Python 3.12.16); the whole script took 152 s. Seed 2026. Reproduce with `python scripts/simulation_study.py`.

All data here is synthetic and generated from a fixed seed, with the truth known in advance. Each number is a count of what abkit's own functions did. A measured rate from N runs has a standard error of about sqrt(rate x (1 - rate) / N); it is shown as `+/-`.

## 1. False positives: fixed horizon, peeking, and the sequential test

A/A tests: both groups have a true conversion rate of 10%, 1,000 new users per group per day, alpha = 0.05. A correct method should call a difference about 5% of the time.

| Days (daily looks) | Runs | Look once at the end | Stop at first p < 0.05 (peeking) | mSPRT, fixed tau | mSPRT, as used by `analyze` |
|---|---|---|---|---|---|
| 7 | 10,000 | 4.84% +/- 0.21% | **16.0%** +/- 0.4% | 0.05% | 0.03% |
| 14 | 10,000 | 5.12% +/- 0.22% | **21.7%** +/- 0.4% | 0.34% | 0.34% |
| 28 | 10,000 | 5.39% +/- 0.23% | **27.6%** +/- 0.4% | 0.81% | 0.86% |

Reading it: looking once gives the promised 5%. Checking daily and stopping at the first 'significant' day multiplies the false-positive rate several times, and it gets worse the longer you keep looking. The always-valid p-value stays under 5% for any number of looks; it is conservative (well under 5%), which is the price of being allowed to stop at any time.

## 2. Power: does the sample-size calculator tell the truth?

Experiments with a real lift, sized by `abkit plan` (rounded up to 14 equal days).

| Baseline | True lift | Users per group | Calculator says | Measured (look once) | mSPRT with 14 daily looks | mSPRT mean stopping day |
|---|---|---|---|---|---|---|
| 10% | +5% | 57,764 | 80.0% | 80.0% +/- 0.6% | 48.4% | 9.1 |
| 10% | +10% | 19,754 | 90.0% | 90.3% +/- 0.5% | 64.3% | 8.4 |
| 3% | +10% | 53,214 | 80.0% | 80.7% +/- 0.6% | 49.8% | 8.9 |
| 30% | +3% | 20,090 | 50.0% | 49.1% +/- 0.8% | 16.6% | 9.8 |

(4,000 runs per row.) The measured power matches the calculator. The sequential test finds fewer of the real effects at the same sample size: that is the honest cost of early stopping, and why `abkit analyze` uses the ordinary test once the planned sample is reached and the sequential one only before that.

## 3. CUPED: measured variance reduction

1,000 users per group; the metric is correlated with a pre-period value. Theory says the variance falls by the correlation squared.

| Correlation | Theory | Mean reported by abkit | Actual drop in the estimate's variance | A/A false positives, plain | A/A false positives, CUPED | Power, plain | Power, CUPED |
|---|---|---|---|---|---|---|---|
| 0.3 | 9% | 9.0% | 12.1% | 5.0% | 4.5% | 59.2% | 63.6% |
| 0.5 | 25% | 25.0% | 24.3% | 4.7% | 4.7% | 59.5% | 72.2% |
| 0.7 | 49% | 49.0% | 50.4% | 5.3% | 4.9% | 60.3% | 87.7% |
| 0.9 | 81% | 81.0% | 81.1% | 5.2% | 4.8% | 58.9% | 100.0% |

(2,000 runs per row; the true effect in the power columns is 0.1 standard deviations.) The 'actual drop' column compares the spread of the estimates across runs, so it does not rely on abkit's own variance formula. CUPED keeps the false-positive rate at 5% and turns the saved variance into power.

## 4. Ratio metrics: page views are not users

Click-through rate A/A test, 1,500 users per group, each with several page views and their own click habit.

| Method | False-positive rate |
|---|---|
| z-test treating every page view as independent (wrong) | **11.9%** |
| Delta method with the user as the unit (abkit) | 5.4% +/- 0.5% |

(2,000 runs.)

## 5. Many metrics: the chance of at least one false win

20 conversion metrics, none of which really moved.

| Correction | Chance at least one metric looks significant |
|---|---|
| None | **65.3%** (theory 64.2%) |
| Bonferroni | 5.5% |
| Benjamini-Hochberg | 5.7% |

(5,000 runs.)

## 6. Skewed revenue

Revenue per user where 10% of users buy and order values have a long tail, 2,000 users per group, A/A.

| Method | Rate | Runs |
|---|---|---|
| Welch's t-test false positives | 4.2% +/- 0.4% | 2,000 |
| Bootstrap 95% interval does not contain zero | 3.8% +/- 0.9% | 500 |

## 7. The SRM alarm

1,000,000 users split 50/50, 20,000 runs.

| Situation | Alarm fires |
|---|---|
| Fair split, threshold p < 0.0005 (abkit) | 0.06% |
| Fair split, if the threshold were p < 0.05 | 4.8% |
| 1% of treatment users silently lost, threshold p < 0.0005 | 94.0% |

The strict threshold almost never cries wolf and still catches a 1% loss at this size.

