"""Compute reference values with SciPy and statsmodels and save them as a fixture.

abkit itself never imports SciPy: its statistics are written from scratch.
This script is the one place where the trusted libraries are used. Run it once
in a throw-away virtual environment:

    python -m venv /tmp/ref && /tmp/ref/bin/pip install scipy statsmodels
    /tmp/ref/bin/python scripts/make_reference_fixtures.py

It writes tests/fixtures/reference.json, which records the library versions.
The tests and scripts/accuracy_table.py then compare abkit against that file.
All inputs are synthetic and generated from a fixed seed.
"""

from __future__ import annotations

import json
import platform
from pathlib import Path

import numpy as np
import scipy
import statsmodels
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats import multitest, proportion
from statsmodels.stats import power as smpower

OUT = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "reference.json"
rng = np.random.default_rng(20261224)


def f(x) -> float:
    return float(x)


def normal() -> dict:
    xs = [round(v, 4) for v in np.linspace(-38, 38, 761)]
    ps = sorted(
        {10.0**-e for e in (300, 250, 200, 150, 100, 75, 50, 30, 20, 15, 12, 10, 8, 6, 5, 4, 3)}
        | {round(v, 6) for v in np.linspace(0.0005, 0.9995, 1000)}
    )
    return {
        "x": xs,
        "cdf": [f(stats.norm.cdf(x)) for x in xs],
        "sf": [f(stats.norm.sf(x)) for x in xs],
        "p": ps,
        "ppf": [f(stats.norm.ppf(p)) for p in ps],
        "isf": [f(stats.norm.isf(p)) for p in ps],
    }


T_DFS = [1, 2, 3, 4, 5, 7, 10, 15, 20, 30, 50, 100, 200, 500, 1000, 1e4, 1e5, 1e6]
T_DFS += [1.5, 2.5, 7.3, 46.8, 1088.0148, 88212.4]
TAIL_PS = [1e-15, 1e-12, 1e-10, 1e-8, 1e-6, 1e-5, 1e-4, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025]
TAIL_PS += [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.975, 0.99, 0.995, 0.999]


def student_t() -> list[dict]:
    ts = sorted(
        {round(v, 4) for v in np.linspace(-40, 40, 161)}
        | {round(v, 4) for v in np.linspace(-4, 4, 161)}
    )
    out = []
    for df in T_DFS:
        out.append(
            {
                "df": df,
                "t": ts,
                "cdf": [f(stats.t.cdf(t, df)) for t in ts],
                "sf": [f(stats.t.sf(t, df)) for t in ts],
                "p": TAIL_PS,
                "ppf": [f(stats.t.ppf(p, df)) for p in TAIL_PS],
            }
        )
    return out


def chi_square() -> list[dict]:
    mult = [0.001, 0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0, 1.05]
    mult += [1.1, 1.2, 1.3, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 5.0, 7.5, 10.0, 15.0, 25.0, 50.0]
    out = []
    for df in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 30, 50, 100, 200, 500, 1000, 1e4, 0.5, 2.7]:
        xs = [df * m for m in mult] + [0.5, 1.0, 3.841458820694124, 6.9, 10.83, 20.0, 40.0]
        out.append(
            {
                "df": df,
                "x": xs,
                "cdf": [f(stats.chi2.cdf(x, df)) for x in xs],
                "sf": [f(stats.chi2.sf(x, df)) for x in xs],
                "p": TAIL_PS,
                "ppf": [f(stats.chi2.ppf(p, df)) for p in TAIL_PS],
                "isf": [f(stats.chi2.isf(p, df)) for p in TAIL_PS],
            }
        )
    return out


def two_proportions() -> list[dict]:
    out = []
    for _ in range(300):
        n_a = int(10 ** rng.uniform(1.5, 6.5))
        n_b = max(20, int(n_a * rng.uniform(0.3, 3.0)))
        p = 10 ** rng.uniform(-3, -0.05)
        lift = rng.uniform(-0.3, 0.3)
        x_a = int(rng.binomial(n_a, p))
        x_b = int(rng.binomial(n_b, min(0.999, p * (1 + lift))))
        if x_a + x_b == 0 or x_a + x_b == n_a + n_b:
            continue
        z, pv = proportion.proportions_ztest([x_b, x_a], [n_b, n_a])
        lo, hi = proportion.confint_proportions_2indep(
            x_b, n_b, x_a, n_a, method="wald", compare="diff", alpha=0.05
        )
        out.append(
            {"x_a": x_a, "n_a": n_a, "x_b": x_b, "n_b": n_b}
            | {"z": f(z), "p": f(pv), "ci_low": f(lo), "ci_high": f(hi)}
        )
    return out


def welch() -> list[dict]:
    out = []
    for i in range(300):
        n_a = int(10 ** rng.uniform(0.5, 4.2)) + 2
        n_b = int(10 ** rng.uniform(0.5, 4.2)) + 2
        if i % 3 == 0:
            a, b = rng.normal(10, 2, n_a), rng.normal(10.2, 3, n_b)
        elif i % 3 == 1:
            a, b = rng.exponential(5, n_a), rng.exponential(5.5, n_b)
        else:  # mostly zeros with a long tail, like revenue per user
            a = rng.lognormal(3, 1.2, n_a) * (rng.random(n_a) < 0.2)
            b = rng.lognormal(3.05, 1.2, n_b) * (rng.random(n_b) < 0.2)
        if np.var(a) == 0 or np.var(b) == 0:
            continue
        res = stats.ttest_ind(b, a, equal_var=False)
        ci = res.confidence_interval(0.95)
        out.append(
            {
                "mean_a": f(np.mean(a)),
                "var_a": f(np.var(a, ddof=1)),
                "n_a": n_a,
                "mean_b": f(np.mean(b)),
                "var_b": f(np.var(b, ddof=1)),
                "n_b": n_b,
                "t": f(res.statistic),
                "p": f(res.pvalue),
                "df": f(res.df),
                "ci_low": f(ci.low),
                "ci_high": f(ci.high),
            }
        )
    return out


def srm() -> list[dict]:
    out = []
    for _ in range(300):
        k = int(rng.integers(2, 5))
        ratios = [float(rng.choice([1, 1, 1, 2, 3, 9])) for _ in range(k)]
        total = int(10 ** rng.uniform(2, 7))
        probs = np.array(ratios) / sum(ratios)
        skew = rng.uniform(-0.02, 0.02, k) * (rng.random() < 0.5)
        actual = np.clip(probs + skew, 1e-4, None)
        counts = rng.multinomial(total, actual / actual.sum())
        expected = probs * counts.sum()
        res = stats.chisquare(counts, expected)
        out.append(
            {
                "counts": [int(c) for c in counts],
                "ratios": ratios,
                "chi2": f(res.statistic),
                "p": f(res.pvalue),
            }
        )
    return out


def multiple() -> list[dict]:
    out = []
    for _ in range(150):
        m = int(rng.integers(1, 40))
        ps = [f(v) for v in rng.random(m) ** rng.uniform(1, 6)]
        if m > 3:
            ps[1] = ps[0]  # ties
        out.append(
            {
                "p": ps,
                "bh": [f(v) for v in multitest.multipletests(ps, method="fdr_bh")[1]],
                "bonferroni": [f(v) for v in multitest.multipletests(ps, method="bonferroni")[1]],
            }
        )
    return out


def power() -> dict:
    props, means = [], []
    for _ in range(400):
        p_a = f(10 ** rng.uniform(-3, -0.1))
        rel = f(rng.uniform(0.01, 0.4) * rng.choice([-1, 1]))
        p_b = p_a * (1 + rel)
        if not 0 < p_b < 1:
            continue
        n_a = f(int(10 ** rng.uniform(2, 6.5)))
        ratio = f(rng.choice([1.0, 1.0, 0.5, 2.0, 9.0, 1.5]))
        alpha = f(rng.choice([0.05, 0.05, 0.01, 0.1]))
        target = f(rng.choice([0.8, 0.9, 0.95, 0.5]))
        # statsmodels: group 1 is the one with nobs1; here that is group A.
        pw = proportion.power_proportions_2indep(
            p_a - p_b, p_b, n_a, ratio=ratio, alpha=alpha, return_results=False
        )
        n_needed = proportion.samplesize_proportions_2indep_onetail(
            p_a - p_b, p_b, target, ratio=ratio, alpha=alpha, alternative="two-sided"
        )
        props.append(
            {"p_a": p_a, "p_b": f(p_b), "n_a": n_a, "ratio": ratio, "alpha": alpha}
            | {"power": f(pw), "target": target, "n_needed": f(n_needed)}
        )
    engine = smpower.NormalIndPower()
    for _ in range(400):
        d = f(10 ** rng.uniform(-2.5, -0.3) * rng.choice([-1, 1]))
        n_a = f(int(10 ** rng.uniform(1.5, 6)))
        ratio = f(rng.choice([1.0, 1.0, 0.5, 2.0, 9.0]))
        alpha = f(rng.choice([0.05, 0.05, 0.01, 0.1]))
        target = f(rng.choice([0.8, 0.9, 0.95]))
        pw = engine.power(d, n_a, alpha, ratio=ratio, alternative="two-sided")
        n_needed = engine.solve_power(abs(d), None, alpha, target, ratio=ratio)
        means.append(
            {"d": d, "n_a": n_a, "ratio": ratio, "alpha": alpha}
            | {"power": f(pw), "target": target, "n_needed": f(n_needed)}
        )
    return {"proportions": props, "means": means}


def regression() -> list[dict]:
    out = []
    for _ in range(60):
        n = int(rng.integers(3, 40))
        x = [f(v) for v in np.arange(n)]
        y = [f(v) for v in rng.normal(0, 1, n) + rng.uniform(-0.2, 0.2) * np.arange(n)]
        res = stats.linregress(x, y)
        out.append(
            {"x": x, "y": y, "slope": f(res.slope), "intercept": f(res.intercept)}
            | {"r": f(res.rvalue), "p": f(res.pvalue), "stderr": f(res.stderr)}
        )
    return out


def percentiles() -> list[dict]:
    out = []
    for _ in range(60):
        n = int(rng.integers(1, 60))
        v = sorted(f(x) for x in rng.lognormal(2, 1, n))
        q = f(rng.choice([50, 90, 95, 99, 99.9, 2.5, 97.5, 0, 100, 33.3]))
        out.append({"values": v, "q": q, "result": f(np.percentile(v, q))})
    return out


def ratio_metric() -> list[dict]:
    """Delta-method variance of sum(clicks)/sum(views) versus the
    cluster-robust variance of the mean of per-view outcomes (clusters =
    users, no small-sample correction). They are the same quantity up to the
    factor n/(n-1)."""
    out = []
    for _ in range(25):
        n = int(rng.integers(30, 80))
        views = rng.integers(1, 12, n)
        rate = rng.beta(2, 8, n)
        clicks = rng.binomial(views, rate)
        y, groups = [], []
        for u in range(n):
            y += [1.0] * int(clicks[u]) + [0.0] * int(views[u] - clicks[u])
            groups += [u] * int(views[u])
        fit = sm.OLS(np.array(y), np.ones(len(y))).fit(
            cov_type="cluster",
            cov_kwds={"groups": np.array(groups), "use_correction": False},
        )
        out.append(
            {
                "num": [f(c) for c in clicks],
                "den": [f(v) for v in views],
                "ratio": f(fit.params[0]),
                "cluster_var": f(fit.bse[0] ** 2),
            }
        )
    return out


def cuped() -> list[dict]:
    """CUPED with a pooled theta is the same estimate as the treatment
    coefficient of the regression y ~ 1 + treatment + x (ANCOVA)."""
    out = []
    for _ in range(25):
        n_a, n_b = int(rng.integers(40, 90)), int(rng.integers(40, 90))
        x_a, x_b = rng.gamma(2, 5, n_a), rng.gamma(2, 5, n_b)
        rho = rng.uniform(0.2, 1.5)
        y_a = rho * x_a + rng.normal(0, 6, n_a)
        y_b = rho * x_b + rng.normal(0.8, 6, n_b)
        y = np.concatenate([y_a, y_b])
        design = np.column_stack(
            [np.ones(n_a + n_b), np.r_[np.zeros(n_a), np.ones(n_b)], np.r_[x_a, x_b]]
        )
        fit = sm.OLS(y, design).fit()
        out.append(
            {
                "y_a": [f(v) for v in y_a],
                "x_a": [f(v) for v in x_a],
                "y_b": [f(v) for v in y_b],
                "x_b": [f(v) for v in x_b],
                "theta": f(fit.params[2]),
                "effect": f(fit.params[1]),
            }
        )
    return out


def main() -> None:
    data = {
        "about": "Reference values for abkit, computed once with SciPy and statsmodels. "
        "All inputs are synthetic (seed 20261224).",
        "versions": {
            "scipy": scipy.__version__,
            "statsmodels": statsmodels.__version__,
            "numpy": np.__version__,
            "python": platform.python_version(),
        },
        "normal": normal(),
        "student_t": student_t(),
        "chi_square": chi_square(),
        "two_proportions": two_proportions(),
        "welch": welch(),
        "srm": srm(),
        "multiple": multiple(),
        "power": power(),
        "regression": regression(),
        "percentiles": percentiles(),
        "ratio_metric": ratio_metric(),
        "cuped": cuped(),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
