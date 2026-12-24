# Accuracy against SciPy and statsmodels

Recorded 2026-12-24 with Python 3.12.16 on Darwin arm64. Reference values: SciPy 1.18.1, statsmodels 0.15.0, NumPy 2.5.5 (computed once with Python 3.12.16 and saved in `tests/fixtures/reference.json`). Reproduce with `python scripts/accuracy_table.py`.

**32,588 reference values compared.** 'Largest relative difference' is |abkit - reference| / |reference|, the strict measure: a p-value of 1e-200 has to be right in its leading digits, not just close to zero. 'Digits' is how many significant digits agree in the worst case.

| Area | Quantity | Reference function | Values | Largest absolute difference | Largest relative difference | Digits |
|---|---|---|---|---|---|---|
| Normal | CDF | `scipy.stats.norm.cdf` | 761 | 1.1e-16 | 2.4e-13 | 12 |
| Normal | survival function (p-values) | `scipy.stats.norm.sf` | 761 | 1.1e-16 | 2.4e-13 | 12 |
| Normal | inverse CDF | `scipy.stats.norm.ppf` | 1,017 | 7.1e-15 | 1.9e-14 | 13 |
| Normal | inverse survival function | `scipy.stats.norm.isf` | 1,017 | 7.1e-15 | 1.9e-14 | 13 |
| Student's t | CDF | `scipy.stats.t.cdf` | 7,320 | 1.6e-13 | 3.0e-11 | 10 |
| Student's t | survival function (p-values) | `scipy.stats.t.sf` | 7,320 | 1.6e-13 | 3.0e-11 | 10 |
| Student's t | inverse CDF | `scipy.stats.t.ppf` | 672 | 1.2e+00 | 3.1e-12 | 11 |
| Chi-square | CDF | `scipy.stats.chi2.cdf` | 777 | 4.1e-15 | 3.1e-13 | 12 |
| Chi-square | survival function (p-values) | `scipy.stats.chi2.sf` | 777 | 4.3e-15 | 1.0e-12 | 11 |
| Chi-square | inverse CDF | `scipy.stats.chi2.ppf` | 588 | 9.5e-11 | 9.8e-15 | 14 |
| Chi-square | inverse survival function | `scipy.stats.chi2.isf` | 588 | 1.0e-10 | 7.3e-14 | 13 |
| Two-proportion z-test | z statistic | `statsmodels proportions_ztest` | 286 | 0 (identical) | 0 (identical) | 16 |
| Two-proportion z-test | p-value | `statsmodels proportions_ztest` | 286 | 2.2e-16 | 2.2e-13 | 12 |
| Two-proportion z-test | 95% interval ends | `statsmodels confint_proportions_2indep` | 572 | 5.6e-17 | 1.3e-13 | 12 |
| Welch's t-test | t statistic | `scipy.stats.ttest_ind(equal_var=False)` | 292 | 1.8e-15 | 3.1e-16 | 15 |
| Welch's t-test | degrees of freedom | `scipy.stats.ttest_ind(equal_var=False)` | 292 | 5.5e-12 | 5.5e-16 | 15 |
| Welch's t-test | p-value | `scipy.stats.ttest_ind(equal_var=False)` | 292 | 7.4e-15 | 1.5e-13 | 12 |
| Welch's t-test | 95% interval ends | `scipy.stats.ttest_ind(equal_var=False)` | 584 | 1.4e-13 | 5.1e-12 | 11 |
| Sample ratio mismatch | chi-square statistic | `scipy.stats.chisquare` | 300 | 3.6e-12 | 2.2e-16 | 15 |
| Sample ratio mismatch | p-value | `scipy.stats.chisquare` | 300 | 4.7e-15 | 1.1e-13 | 12 |
| Multiple comparisons | Benjamini-Hochberg | `statsmodels multipletests fdr_bh` | 2,923 | 1.1e-16 | 2.6e-16 | 15 |
| Multiple comparisons | Bonferroni | `statsmodels multipletests bonferroni` | 2,923 | 0 (identical) | 0 (identical) | 16 |
| Power, conversion | power | `statsmodels power_proportions_2indep` | 400 | 2.5e-16 | 2.4e-15 | 14 |
| Power, conversion | sample size | `statsmodels samplesize_proportions_2indep_onetail` | 400 | 3.7e-09 | 8.4e-16 | 15 |
| Power, averages | power | `statsmodels NormalIndPower.power` | 400 | 3.3e-16 | 2.3e-15 | 14 |
| Power, averages | sample size | `statsmodels NormalIndPower.solve_power` | 400 | 5.2e+01 | 5.2e-05 | 4 |
| Trend line (novelty check) | slope and its standard error | `scipy linregress` | 120 | 1.1e-16 | 3.3e-14 | 13 |
| Trend line (novelty check) | p-value | `scipy.stats.linregress` | 60 | 1.6e-15 | 2.1e-14 | 13 |
| Winsorising | percentile cap | `numpy.percentile` | 60 | 1.1e-13 | 1.3e-15 | 14 |
| Ratio metric (delta method) | ratio | `statsmodels OLS, cluster-robust` | 25 | 1.7e-16 | 7.5e-16 | 15 |
| Ratio metric (delta method) | variance | `statsmodels OLS, cluster-robust` | 25 | 2.0e-18 | 2.7e-15 | 14 |
| CUPED | theta | `statsmodels OLS (ANCOVA)` | 25 | 1.6e-15 | 1.3e-15 | 14 |
| CUPED | adjusted difference | `statsmodels OLS (ANCOVA)` | 25 | 1.9e-14 | 8.8e-14 | 13 |

## What was compared

- **Normal:** 761 points from -38 to 38 (p-values down to 1e-300) and 1,017 probabilities from 1e-300 to 0.9995 for the inverse.
- **Student's t:** 24 degrees of freedom from 1 to 1,000,000 (including fractional ones, as Welch's test produces), 305 t values from -40 to 40, 28 probabilities from 1e-15 to 0.999 for the inverse.
- **Chi-square:** 21 degrees of freedom from 0.5 to 10,000, 37 points each, the same 28 probabilities for the inverse.
- **Tests:** about 300 random cases each for the two-proportion z-test, Welch's t-test (bell-shaped, skewed and mostly-zero data) and the SRM chi-square test; 150 p-value lists for the corrections; 400 cases each for the two power calculators.
- **Ratio metric and CUPED** have no ready-made function in SciPy, so they are checked against an independent method that must give the same answer: the delta-method variance against a cluster-robust regression (clusters = users), and CUPED against the treatment coefficient of the regression `y ~ treatment + pre-period value`.

## Where the agreement is weakest, and why

- **Student's t with very large degrees of freedom** (around a million) agrees to about 10 significant digits instead of 13. The incomplete beta function is evaluated at a point extremely close to 1 there, and ordinary double precision cannot hold that point exactly. A p-value of 0.0438870669 versus 0.0438870670 changes no decision.
- **Sample size for averages** differs from statsmodels in the fifth significant digit (a few users in a hundred thousand). statsmodels solves the power equation numerically and includes the tiny chance of a significant result in the wrong direction; abkit uses the textbook closed form, which leaves it out.
- **The sequential test (mSPRT) and the bootstrap** have no reference implementation in SciPy or statsmodels. The mSPRT is tested against the paper's formulas typed out literally and by simulation; the bootstrap by simulation and against Welch's interval. See [SIMULATIONS.md](SIMULATIONS.md).

Excluding the sample-size row explained above, the worst relative difference anywhere is 3.0e-11.

