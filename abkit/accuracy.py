"""Compare abkit's from-scratch statistics with saved SciPy/statsmodels values.

The reference file is produced once by scripts/make_reference_fixtures.py.
This module walks through it, recomputes every value with abkit, and reports
the largest disagreement per quantity. The tests assert on these numbers and
scripts/accuracy_table.py publishes them as docs/ACCURACY.md.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from abkit import dist, guardrails, power, stats


@dataclass
class Row:
    group: str
    quantity: str
    reference: str
    count: int = 0
    max_abs: float = 0.0
    max_rel: float = 0.0

    def add(self, got: float, want: float) -> None:
        self.count += 1
        if math.isinf(want) or math.isinf(got):
            if got != want:
                self.max_abs = self.max_rel = math.inf
            return
        err = abs(got - want)
        self.max_abs = max(self.max_abs, err)
        # Below 1e-290 doubles lose digits by design (subnormal numbers).
        if abs(want) > 1e-290:
            self.max_rel = max(self.max_rel, err / abs(want))


def compare(ref: dict) -> list[Row]:
    rows: list[Row] = []

    def row(group: str, quantity: str, reference: str) -> Row:
        r = Row(group, quantity, reference)
        rows.append(r)
        return r

    # ---- distributions ---------------------------------------------------
    n = ref["normal"]
    r_cdf = row("Normal", "CDF", "scipy.stats.norm.cdf")
    r_sf = row("Normal", "survival function (p-values)", "scipy.stats.norm.sf")
    for x, c, s in zip(n["x"], n["cdf"], n["sf"], strict=True):
        r_cdf.add(dist.norm_cdf(x), c)
        r_sf.add(dist.norm_sf(x), s)
    r_ppf = row("Normal", "inverse CDF", "scipy.stats.norm.ppf")
    r_isf = row("Normal", "inverse survival function", "scipy.stats.norm.isf")
    for p, q, i in zip(n["p"], n["ppf"], n["isf"], strict=True):
        r_ppf.add(dist.norm_ppf(p), q)
        r_isf.add(dist.norm_isf(p), i)

    r_cdf = row("Student's t", "CDF", "scipy.stats.t.cdf")
    r_sf = row("Student's t", "survival function (p-values)", "scipy.stats.t.sf")
    r_ppf = row("Student's t", "inverse CDF", "scipy.stats.t.ppf")
    for block in ref["student_t"]:
        df = block["df"]
        for t, c, s in zip(block["t"], block["cdf"], block["sf"], strict=True):
            r_cdf.add(dist.t_cdf(t, df), c)
            r_sf.add(dist.t_sf(t, df), s)
        for p, q in zip(block["p"], block["ppf"], strict=True):
            r_ppf.add(dist.t_ppf(p, df), q)

    r_cdf = row("Chi-square", "CDF", "scipy.stats.chi2.cdf")
    r_sf = row("Chi-square", "survival function (p-values)", "scipy.stats.chi2.sf")
    r_ppf = row("Chi-square", "inverse CDF", "scipy.stats.chi2.ppf")
    r_isf = row("Chi-square", "inverse survival function", "scipy.stats.chi2.isf")
    for block in ref["chi_square"]:
        df = block["df"]
        for x, c, s in zip(block["x"], block["cdf"], block["sf"], strict=True):
            r_cdf.add(dist.chi2_cdf(x, df), c)
            r_sf.add(dist.chi2_sf(x, df), s)
        for p, q, i in zip(block["p"], block["ppf"], block["isf"], strict=True):
            r_ppf.add(dist.chi2_ppf(p, df), q)
            r_isf.add(dist.chi2_isf(p, df), i)

    # ---- tests -----------------------------------------------------------
    sm_z = "statsmodels proportions_ztest"
    r_z = row("Two-proportion z-test", "z statistic", sm_z)
    r_p = row("Two-proportion z-test", "p-value", sm_z)
    r_ci = row(
        "Two-proportion z-test", "95% interval ends", "statsmodels confint_proportions_2indep"
    )
    for c in ref["two_proportions"]:
        res = stats.two_proportion_ztest(c["x_a"], c["n_a"], c["x_b"], c["n_b"])
        r_z.add(res.statistic, c["z"])
        r_p.add(res.p_value, c["p"])
        r_ci.add(res.ci_low, c["ci_low"])
        r_ci.add(res.ci_high, c["ci_high"])

    sp_t = "scipy.stats.ttest_ind(equal_var=False)"
    r_t = row("Welch's t-test", "t statistic", sp_t)
    r_df = row("Welch's t-test", "degrees of freedom", sp_t)
    r_p = row("Welch's t-test", "p-value", sp_t)
    r_ci = row("Welch's t-test", "95% interval ends", sp_t)
    for c in ref["welch"]:
        res = stats.welch_from_stats(
            c["mean_a"], c["var_a"], c["n_a"], c["mean_b"], c["var_b"], c["n_b"]
        )
        r_t.add(res.statistic, c["t"])
        r_df.add(res.df, c["df"])
        r_p.add(res.p_value, c["p"])
        r_ci.add(res.ci_low, c["ci_low"])
        r_ci.add(res.ci_high, c["ci_high"])

    r_c = row("Sample ratio mismatch", "chi-square statistic", "scipy.stats.chisquare")
    r_p = row("Sample ratio mismatch", "p-value", "scipy.stats.chisquare")
    for c in ref["srm"]:
        res = guardrails.srm_check(c["counts"], c["ratios"])
        r_c.add(res.chi2, c["chi2"])
        r_p.add(res.p_value, c["p"])

    r_bh = row("Multiple comparisons", "Benjamini-Hochberg", "statsmodels multipletests fdr_bh")
    r_bf = row("Multiple comparisons", "Bonferroni", "statsmodels multipletests bonferroni")
    for c in ref["multiple"]:
        for got, want in zip(guardrails.benjamini_hochberg(c["p"]), c["bh"], strict=True):
            r_bh.add(got, want)
        for got, want in zip(guardrails.bonferroni(c["p"]), c["bonferroni"], strict=True):
            r_bf.add(got, want)

    r_pw = row("Power, conversion", "power", "statsmodels power_proportions_2indep")
    r_n = row(
        "Power, conversion", "sample size", "statsmodels samplesize_proportions_2indep_onetail"
    )
    for c in ref["power"]["proportions"]:
        r_pw.add(
            power.power_proportions(c["p_a"], c["p_b"], c["n_a"], c["ratio"], c["alpha"]),
            c["power"],
        )
        r_n.add(
            power.sample_size_proportions(c["p_a"], c["p_b"], c["target"], c["ratio"], c["alpha"]),
            c["n_needed"],
        )
    r_pw = row("Power, averages", "power", "statsmodels NormalIndPower.power")
    r_n = row("Power, averages", "sample size", "statsmodels NormalIndPower.solve_power")
    for c in ref["power"]["means"]:
        r_pw.add(power.power_means(c["d"], 1.0, c["n_a"], c["ratio"], c["alpha"]), c["power"])
        r_n.add(
            power.sample_size_means(abs(c["d"]), 1.0, c["target"], c["ratio"], c["alpha"]),
            c["n_needed"],
        )

    r_s = row("Trend line (novelty check)", "slope and its standard error", "scipy linregress")
    r_p = row("Trend line (novelty check)", "p-value", "scipy.stats.linregress")
    for c in ref["regression"]:
        fit = stats.linear_regression(c["x"], c["y"])
        r_s.add(fit.slope, c["slope"])
        r_s.add(fit.stderr, c["stderr"])
        r_p.add(fit.p_value, c["p"])

    r_q = row("Winsorising", "percentile cap", "numpy.percentile")
    for c in ref["percentiles"]:
        r_q.add(stats.percentile(c["values"], c["q"]), c["result"])

    r_r = row("Ratio metric (delta method)", "ratio", "statsmodels OLS, cluster-robust")
    r_v = row("Ratio metric (delta method)", "variance", "statsmodels OLS, cluster-robust")
    for c in ref["ratio_metric"]:
        ratio, var = stats.ratio_mean_var(c["num"], c["den"])
        users = len(c["num"])
        r_r.add(ratio, c["ratio"])
        # The delta method divides by n - 1; the reference divides by n.
        r_v.add(var * (users - 1) / users, c["cluster_var"])

    r_th = row("CUPED", "theta", "statsmodels OLS (ANCOVA)")
    r_ef = row("CUPED", "adjusted difference", "statsmodels OLS (ANCOVA)")
    for c in ref["cuped"]:
        res = guardrails.cuped(c["y_a"], c["x_a"], c["y_b"], c["x_b"])
        r_th.add(res.theta, c["theta"])
        r_ef.add(res.comparison.diff, c["effect"])
    return rows


def digits(err: float) -> int:
    """How many decimal places two numbers agree to, given their difference."""
    if err <= 0.0:
        return 16
    return max(0, min(16, math.floor(-math.log10(err))))
