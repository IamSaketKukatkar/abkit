"""The statistical tests used to compare a control group with a treatment group.

Throughout, "A" is the control (the old experience) and "B" is the treatment
(the new one). Every function returns a :class:`Comparison` holding

* the two group averages,
* the absolute difference B - A with its confidence interval,
* the relative lift (B - A) / A with its confidence interval,
* a p-value: how often a difference at least this large would show up by
  luck alone if A and B were really the same.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from abkit import dist


class StatsError(ValueError):
    """Raised when a test cannot be computed from the numbers given."""


@dataclass(frozen=True)
class Comparison:
    method: str
    n_a: int
    n_b: int
    mean_a: float
    mean_b: float
    diff: float
    ci_low: float
    ci_high: float
    lift: float | None  # relative change, 0.05 means +5%
    lift_ci_low: float | None
    lift_ci_high: float | None
    statistic: float | None
    p_value: float | None
    df: float | None = None
    se: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------


def check_alpha(alpha: float) -> None:
    if not (0.0 < alpha < 1.0):
        raise StatsError("alpha must be between 0 and 1 (for example 0.05)")


def mean(values: Sequence[float]) -> float:
    if not values:
        raise StatsError("cannot take the mean of no values")
    return math.fsum(values) / len(values)


def variance(values: Sequence[float], mu: float | None = None) -> float:
    """Sample variance (divides by n - 1)."""
    n = len(values)
    if n < 2:
        raise StatsError("need at least two values to measure spread")
    if mu is None:
        mu = mean(values)
    return math.fsum((v - mu) * (v - mu) for v in values) / (n - 1)


def covariance(x: Sequence[float], y: Sequence[float]) -> float:
    n = len(x)
    if n != len(y):
        raise StatsError("x and y must have the same length")
    if n < 2:
        raise StatsError("need at least two values to measure spread")
    mx, my = mean(x), mean(y)
    return math.fsum((a - mx) * (b - my) for a, b in zip(x, y, strict=True)) / (n - 1)


def percentile(sorted_values: Sequence[float], q: float) -> float:
    """Percentile with linear interpolation between neighbours (the default
    rule in NumPy). ``q`` is between 0 and 100; the input must be sorted."""
    if not sorted_values:
        raise StatsError("cannot take a percentile of no values")
    if not 0.0 <= q <= 100.0:
        raise StatsError("percentile must be between 0 and 100")
    pos = (len(sorted_values) - 1) * q / 100.0
    lo = math.floor(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = pos - lo
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * frac


def relative_lift(
    mean_a: float, var_mean_a: float, mean_b: float, var_mean_b: float, alpha: float = 0.05
) -> tuple[float | None, float | None, float | None]:
    """Relative lift mean_b / mean_a - 1 with a delta-method interval.

    ``var_mean_*`` is the variance of each *average* (spread squared divided
    by n). A ratio of two noisy numbers is noisier than either, and the delta
    method is the standard way to work out by how much: it replaces the ratio
    with its straight-line approximation around the true means.
    """
    if mean_a <= 0.0:
        return None, None, None
    lift = mean_b / mean_a - 1.0
    var = var_mean_b / mean_a**2 + mean_b**2 * var_mean_a / mean_a**4
    half = dist.norm_isf(alpha / 2.0) * math.sqrt(max(var, 0.0))
    return lift, lift - half, lift + half


# --------------------------------------------------------------------------
# Conversion rate: two-proportion z-test
# --------------------------------------------------------------------------


def two_proportion_ztest(
    conv_a: int, n_a: int, conv_b: int, n_b: int, alpha: float = 0.05
) -> Comparison:
    """Compare two conversion rates.

    The p-value uses the pooled rate (under "no difference" both groups share
    one rate). The confidence interval uses each group's own rate, because an
    interval describes the difference we actually saw.
    """
    check_alpha(alpha)
    for conv, n in ((conv_a, n_a), (conv_b, n_b)):
        if n <= 0:
            raise StatsError("each group needs at least one user")
        if conv < 0 or conv > n:
            raise StatsError("conversions must be between 0 and the group size")
    p_a, p_b = conv_a / n_a, conv_b / n_b
    diff = p_b - p_a
    pooled = (conv_a + conv_b) / (n_a + n_b)
    se_pooled = math.sqrt(pooled * (1.0 - pooled) * (1.0 / n_a + 1.0 / n_b))
    if se_pooled > 0.0:
        z = diff / se_pooled
        p_value = 2.0 * dist.norm_sf(abs(z))
    else:  # nobody converted, or everybody did: no evidence either way
        z, p_value = 0.0, 1.0
    var_a = p_a * (1.0 - p_a) / n_a
    var_b = p_b * (1.0 - p_b) / n_b
    se = math.sqrt(var_a + var_b)
    half = dist.norm_isf(alpha / 2.0) * se
    lift, lift_lo, lift_hi = relative_lift(p_a, var_a, p_b, var_b, alpha)
    return Comparison(
        method="two-proportion z-test",
        n_a=n_a,
        n_b=n_b,
        mean_a=p_a,
        mean_b=p_b,
        diff=diff,
        ci_low=diff - half,
        ci_high=diff + half,
        lift=lift,
        lift_ci_low=lift_lo,
        lift_ci_high=lift_hi,
        statistic=z,
        p_value=p_value,
        se=se,
    )


# --------------------------------------------------------------------------
# Averages such as revenue per user: Welch's t-test
# --------------------------------------------------------------------------


def welch_from_stats(
    mean_a: float,
    var_a: float,
    n_a: int,
    mean_b: float,
    var_b: float,
    n_b: int,
    alpha: float = 0.05,
    method: str = "Welch's t-test",
) -> Comparison:
    """Welch's t-test from each group's mean, sample variance and size.

    Welch's version does not assume the two groups have the same spread, which
    is the safe default: a treatment often changes the spread too.
    """
    check_alpha(alpha)
    if n_a < 2 or n_b < 2:
        raise StatsError("each group needs at least two users")
    if var_a < 0.0 or var_b < 0.0:
        raise StatsError("a variance cannot be negative")
    va, vb = var_a / n_a, var_b / n_b
    se = math.sqrt(va + vb)
    diff = mean_b - mean_a
    if se > 0.0:
        df = (va + vb) ** 2 / (va * va / (n_a - 1) + vb * vb / (n_b - 1))
        t = diff / se
        p_value = 2.0 * dist.t_sf(abs(t), df)
        half = dist.t_isf(alpha / 2.0, df) * se
    else:  # every value identical: no spread, nothing to test
        df = float(n_a + n_b - 2)
        t, p_value, half = 0.0, 1.0, 0.0
    lift, lift_lo, lift_hi = relative_lift(mean_a, va, mean_b, vb, alpha)
    return Comparison(
        method=method,
        n_a=n_a,
        n_b=n_b,
        mean_a=mean_a,
        mean_b=mean_b,
        diff=diff,
        ci_low=diff - half,
        ci_high=diff + half,
        lift=lift,
        lift_ci_low=lift_lo,
        lift_ci_high=lift_hi,
        statistic=t,
        p_value=p_value,
        df=df,
        se=se,
    )


def welch_ttest(a: Sequence[float], b: Sequence[float], alpha: float = 0.05) -> Comparison:
    if len(a) < 2 or len(b) < 2:
        raise StatsError("each group needs at least two users")
    ma, mb = mean(a), mean(b)
    return welch_from_stats(ma, variance(a, ma), len(a), mb, variance(b, mb), len(b), alpha)


# --------------------------------------------------------------------------
# Bootstrap: no bell-curve assumption at all
# --------------------------------------------------------------------------


def binomial_draw(rng: random.Random, n: int, p: float) -> int:
    """How many of n independent tries succeed, each with probability p.

    Exact, and the same on every Python version: instead of tossing n coins it
    jumps straight from one success to the next (the gap between successes
    follows a geometric distribution), so the work is about n * p steps.
    """
    if n <= 0 or p <= 0.0:
        return 0
    if p >= 1.0:
        return n
    if p > 0.5:
        return n - binomial_draw(rng, n, 1.0 - p)
    log_q = math.log1p(-p)
    count = 0
    pos = 0
    while True:
        u = 1.0 - rng.random()  # in (0, 1], so log is safe
        pos += int(math.log(u) / log_q) + 1
        if pos > n:
            return count
        count += 1


class _Resampler:
    """Draws the mean of a bootstrap resample quickly.

    Product data is mostly zeros (most users do not buy). A resample of n
    users contains Binomial(n, share of non-zero users) non-zero values, so
    only those need to be drawn. The result is exactly the ordinary bootstrap.
    """

    def __init__(self, values: Sequence[float]):
        self.n = len(values)
        nonzero = [v for v in values if v != 0.0]
        self.share = len(nonzero) / self.n
        self.sparse = self.share < 0.5
        self.pool = nonzero if self.sparse else list(values)

    def draw_mean(self, rng: random.Random) -> float:
        if not self.pool:
            return 0.0
        k = binomial_draw(rng, self.n, self.share) if self.sparse else self.n
        return math.fsum(rng.choices(self.pool, k=k)) / self.n if k else 0.0


def bootstrap_diff(
    a: Sequence[float],
    b: Sequence[float],
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> Comparison:
    """Percentile bootstrap for the difference in means and the relative lift.

    The idea: we only have one sample of users, so we imitate "running the
    experiment again" by drawing users from our own sample with replacement,
    many times, and looking at how much the answer moves.
    """
    check_alpha(alpha)
    if len(a) < 2 or len(b) < 2:
        raise StatsError("each group needs at least two users")
    if n_boot < 100:
        raise StatsError("use at least 100 bootstrap resamples")
    rng = random.Random(seed)
    ra, rb = _Resampler(a), _Resampler(b)
    diffs: list[float] = []
    lifts: list[float] = []
    for _ in range(n_boot):
        ma = ra.draw_mean(rng)
        mb = rb.draw_mean(rng)
        diffs.append(mb - ma)
        if ma > 0.0:
            lifts.append(mb / ma - 1.0)
    diffs.sort()
    lifts.sort()
    lo_q, hi_q = 100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)
    mean_a, mean_b = mean(a), mean(b)
    have_lift = mean_a > 0.0 and len(lifts) >= 0.99 * n_boot
    # Share of resamples on the "wrong" side of zero, doubled: a bootstrap
    # p-value. It cannot be smaller than 2 / (n_boot + 1).
    below = sum(1 for d in diffs if d <= 0.0)
    above = sum(1 for d in diffs if d >= 0.0)
    p_value = min(1.0, 2.0 * (min(below, above) + 1) / (n_boot + 1))
    return Comparison(
        method=f"percentile bootstrap ({n_boot} resamples)",
        n_a=len(a),
        n_b=len(b),
        mean_a=mean_a,
        mean_b=mean_b,
        diff=mean_b - mean_a,
        ci_low=percentile(diffs, lo_q),
        ci_high=percentile(diffs, hi_q),
        lift=mean_b / mean_a - 1.0 if mean_a > 0.0 else None,
        lift_ci_low=percentile(lifts, lo_q) if have_lift else None,
        lift_ci_high=percentile(lifts, hi_q) if have_lift else None,
        statistic=None,
        p_value=p_value,
    )


# --------------------------------------------------------------------------
# Ratio metrics (clicks per page view, revenue per order): the delta method
# --------------------------------------------------------------------------


def ratio_mean_var(num: Sequence[float], den: Sequence[float]) -> tuple[float, float]:
    """A ratio metric sum(num) / sum(den) and the variance of that ratio.

    ``num`` and ``den`` hold one number per *user* (for example each user's
    clicks and page views). Users were randomised, not page views, and one
    user's page views are alike, so treating every page view as independent
    makes the result look far more certain than it is. The delta method keeps
    the user as the unit:

        var(R) = ( s_num^2 - 2 R s_num,den + R^2 s_den^2 ) / ( n * mean_den^2 )
    """
    n = len(num)
    if n != len(den):
        raise StatsError("numerator and denominator must have the same length")
    if n < 2:
        raise StatsError("each group needs at least two users")
    m_num, m_den = mean(num), mean(den)
    if m_den <= 0.0:
        raise StatsError("the denominator of a ratio metric must have a positive mean")
    r = m_num / m_den
    v_num, v_den = variance(num, m_num), variance(den, m_den)
    cov = covariance(num, den)
    var = (v_num - 2.0 * r * cov + r * r * v_den) / (n * m_den * m_den)
    return r, max(var, 0.0)


def delta_ratio_test(
    num_a: Sequence[float],
    den_a: Sequence[float],
    num_b: Sequence[float],
    den_b: Sequence[float],
    alpha: float = 0.05,
) -> Comparison:
    """z-test for the difference between two ratio metrics (delta method)."""
    check_alpha(alpha)
    r_a, var_a = ratio_mean_var(num_a, den_a)
    r_b, var_b = ratio_mean_var(num_b, den_b)
    diff = r_b - r_a
    se = math.sqrt(var_a + var_b)
    if se > 0.0:
        z = diff / se
        p_value = 2.0 * dist.norm_sf(abs(z))
    else:
        z, p_value = 0.0, 1.0
    half = dist.norm_isf(alpha / 2.0) * se
    lift, lift_lo, lift_hi = relative_lift(r_a, var_a, r_b, var_b, alpha)
    return Comparison(
        method="delta-method z-test for a ratio",
        n_a=len(num_a),
        n_b=len(num_b),
        mean_a=r_a,
        mean_b=r_b,
        diff=diff,
        ci_low=diff - half,
        ci_high=diff + half,
        lift=lift,
        lift_ci_low=lift_lo,
        lift_ci_high=lift_hi,
        statistic=z,
        p_value=p_value,
        se=se,
    )


# --------------------------------------------------------------------------
# Straight-line fit (used by the novelty check)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class LineFit:
    slope: float
    intercept: float
    r: float
    p_value: float
    stderr: float
    n: int


def linear_regression(x: Sequence[float], y: Sequence[float]) -> LineFit:
    """Least-squares line y = intercept + slope * x, with a t-test of whether
    the slope differs from zero (n - 2 degrees of freedom)."""
    n = len(x)
    if n != len(y):
        raise StatsError("x and y must have the same length")
    if n < 3:
        raise StatsError("need at least three points to fit a trend")
    mx, my = mean(x), mean(y)
    sxx = math.fsum((a - mx) ** 2 for a in x)
    syy = math.fsum((b - my) ** 2 for b in y)
    sxy = math.fsum((a - mx) * (b - my) for a, b in zip(x, y, strict=True))
    if sxx == 0.0:
        raise StatsError("all x values are the same, so a trend cannot be fitted")
    slope = sxy / sxx
    intercept = my - slope * mx
    if syy == 0.0:
        return LineFit(0.0, intercept, 0.0, 1.0, 0.0, n)
    r = max(-1.0, min(1.0, sxy / math.sqrt(sxx * syy)))
    df = n - 2
    resid = max(syy - slope * sxy, 0.0)
    stderr = math.sqrt(resid / df / sxx)
    if stderr == 0.0:
        return LineFit(slope, intercept, r, 0.0, 0.0, n)
    p_value = 2.0 * dist.t_sf(abs(slope / stderr), df)
    return LineFit(slope, intercept, r, p_value, stderr, n)
