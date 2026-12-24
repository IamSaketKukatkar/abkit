"""Checks that stop the classic A/B testing mistakes.

Each function answers one question in plain English:

* :func:`srm_check` - did the two groups get the share of users we planned?
* :func:`bonferroni` / :func:`benjamini_hochberg` - we looked at many metrics;
  which "wins" survive once that is allowed for?
* :func:`winsorize` - are a few huge spenders deciding the result?
* :func:`cuped` - can last month's behaviour explain away some of the noise?
* :func:`simpson_check` - does the overall result point the opposite way to
  every segment?
* :func:`novelty_check` - is the effect fading (or growing) day by day?
* :func:`sample_warnings` - is there simply too little data?
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from abkit import dist
from abkit.stats import (
    Comparison,
    StatsError,
    covariance,
    linear_regression,
    mean,
    percentile,
    variance,
    welch_from_stats,
)

# Microsoft's experimentation team describes using a chi-square test with a
# deliberately strict threshold, "p-value < 0.0005", so that the alarm almost
# never fires by luck (see the README for the source).
SRM_THRESHOLD = 0.0005
SRM_WATCH = 0.01


# --------------------------------------------------------------------------
# Sample ratio mismatch
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class SrmResult:
    observed: list[int]
    expected: list[float]
    ratios: list[float]
    chi2: float
    df: int
    p_value: float
    threshold: float
    status: str  # "ok", "watch" or "fail"

    def to_dict(self) -> dict:
        return asdict(self)


def srm_check(
    counts: Sequence[int],
    ratios: Sequence[float] | None = None,
    threshold: float = SRM_THRESHOLD,
) -> SrmResult:
    """Chi-square goodness-of-fit test of group sizes against the planned split.

    If a 50/50 experiment ends up 50.5/49.5 on a million users, something
    other than the coin flip decided who is in which group (a redirect that
    loses users, a bot filter, a logging bug). Whatever it was probably also
    changed the metrics, so the comparison cannot be trusted.
    """
    k = len(counts)
    if k < 2:
        raise StatsError("need at least two groups to check the split")
    if any(c < 0 for c in counts):
        raise StatsError("group sizes cannot be negative")
    total = sum(counts)
    if total == 0:
        raise StatsError("there are no users in any group")
    if ratios is None:
        ratios = [1.0] * k
    if len(ratios) != k:
        raise StatsError("give one planned share per group")
    if any((not math.isfinite(r)) or r <= 0.0 for r in ratios):
        raise StatsError("planned shares must be positive numbers")
    if not (0.0 < threshold < 1.0):
        raise StatsError("the SRM threshold must be between 0 and 1")
    ratio_sum = math.fsum(ratios)
    shares = [r / ratio_sum for r in ratios]
    expected = [total * s for s in shares]
    chi2 = math.fsum((o - e) ** 2 / e for o, e in zip(counts, expected, strict=True))
    p_value = dist.chi2_sf(chi2, k - 1)
    if p_value < threshold:
        status = "fail"
    elif p_value < SRM_WATCH:
        status = "watch"
    else:
        status = "ok"
    return SrmResult(list(counts), expected, shares, chi2, k - 1, p_value, threshold, status)


# --------------------------------------------------------------------------
# Multiple comparisons
# --------------------------------------------------------------------------


def _check_pvalues(p_values: Sequence[float]) -> None:
    for p in p_values:
        if not (0.0 <= p <= 1.0):
            raise StatsError("p-values must be between 0 and 1")


def bonferroni(p_values: Sequence[float]) -> list[float]:
    """Multiply every p-value by the number of tests (capped at 1).

    Strict: it keeps the chance of even one false alarm below alpha.
    """
    _check_pvalues(p_values)
    m = len(p_values)
    return [min(1.0, p * m) for p in p_values]


def benjamini_hochberg(p_values: Sequence[float]) -> list[float]:
    """Benjamini-Hochberg adjusted p-values.

    Gentler than Bonferroni: instead of "no false alarms at all" it keeps the
    expected *share* of false alarms among the reported wins below alpha.
    Sort the p-values; the i-th smallest of m is multiplied by m / i; then
    each value is lowered to the smallest adjusted value above it in the list,
    so the order never flips.
    """
    _check_pvalues(p_values)
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 1.0
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        running = min(running, p_values[i] * m / rank)
        adjusted[i] = running
    return adjusted


# --------------------------------------------------------------------------
# Outliers
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class WinsorResult:
    percentile: float
    cap: float
    capped_a: int
    capped_b: int
    values_a: list[float]
    values_b: list[float]


def winsorize(a: Sequence[float], b: Sequence[float], pct: float) -> WinsorResult:
    """Cap values above the given percentile (for example 99) at that
    percentile. The cap is found on both groups together, so the same rule is
    applied to control and treatment."""
    if not (50.0 <= pct < 100.0):
        raise StatsError("the winsorising percentile must be at least 50 and below 100")
    if not a or not b:
        raise StatsError("each group needs at least one value")
    cap = percentile(sorted(list(a) + list(b)), pct)
    return WinsorResult(
        percentile=pct,
        cap=cap,
        capped_a=sum(1 for v in a if v > cap),
        capped_b=sum(1 for v in b if v > cap),
        values_a=[min(v, cap) for v in a],
        values_b=[min(v, cap) for v in b],
    )


# --------------------------------------------------------------------------
# CUPED
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class CupedResult:
    theta: float
    correlation: float
    variance_reduction: float  # 0.4 means the variance fell by 40%
    comparison: Comparison
    unadjusted: Comparison

    def to_dict(self) -> dict:
        return {
            "theta": self.theta,
            "correlation": self.correlation,
            "variance_reduction": self.variance_reduction,
            "comparison": self.comparison.to_dict(),
            "unadjusted": self.unadjusted.to_dict(),
        }


def cuped(
    y_a: Sequence[float],
    x_a: Sequence[float],
    y_b: Sequence[float],
    x_b: Sequence[float],
    alpha: float = 0.05,
) -> CupedResult:
    """CUPED: use each user's behaviour *before* the experiment to remove noise.

    ``y`` is the metric during the experiment and ``x`` the same user's value
    before it started. Heavy users were heavy before the test too, and that
    part of the spread has nothing to do with the treatment. CUPED subtracts
    it:

        y_adjusted = y - theta * (x - mean of x),   theta = cov(y, x) / var(x)

    Because ``x`` was fixed before anyone saw the treatment, it is the same on
    average in both groups, so the difference between groups is unchanged on
    average while its variance shrinks by the squared correlation of x and y
    (Deng, Xu, Kohavi and Walker, WSDM 2013, eq. 3 to 5).

    theta is estimated from both groups together (within-group covariance and
    variance, pooled), and the returned figure is the *measured* variance
    reduction on this data, not the theoretical one.
    """
    if len(y_a) != len(x_a) or len(y_b) != len(x_b):
        raise StatsError("each user needs both a pre-period value and a metric value")
    if len(y_a) < 3 or len(y_b) < 3:
        raise StatsError("CUPED needs at least three users per group")
    na, nb = len(y_a), len(y_b)
    my_a, my_b = mean(y_a), mean(y_b)
    vy_a, vy_b = variance(y_a, my_a), variance(y_b, my_b)
    unadjusted = welch_from_stats(my_a, vy_a, na, my_b, vy_b, nb, alpha)
    vx_a, vx_b = variance(x_a), variance(x_b)
    pooled_vx = (vx_a * (na - 1) + vx_b * (nb - 1)) / (na + nb - 2)
    pooled_vy = (vy_a * (na - 1) + vy_b * (nb - 1)) / (na + nb - 2)
    if pooled_vx <= 0.0 or pooled_vy <= 0.0:
        raise StatsError("the pre-period values are all the same, so CUPED cannot help")
    pooled_cov = (covariance(x_a, y_a) * (na - 1) + covariance(x_b, y_b) * (nb - 1)) / (na + nb - 2)
    theta = pooled_cov / pooled_vx
    mx = (math.fsum(x_a) + math.fsum(x_b)) / (na + nb)
    adj_a = [y - theta * (x - mx) for y, x in zip(y_a, x_a, strict=True)]
    adj_b = [y - theta * (x - mx) for y, x in zip(y_b, x_b, strict=True)]
    ma, mb = mean(adj_a), mean(adj_b)
    va, vb = variance(adj_a, ma), variance(adj_b, mb)
    comparison = welch_from_stats(ma, va, na, mb, vb, nb, alpha, method="Welch's t-test on CUPED")
    pooled_adj = (va * (na - 1) + vb * (nb - 1)) / (na + nb - 2)
    return CupedResult(
        theta=theta,
        correlation=pooled_cov / math.sqrt(pooled_vx * pooled_vy),
        variance_reduction=1.0 - pooled_adj / pooled_vy,
        comparison=comparison,
        unadjusted=unadjusted,
    )


# --------------------------------------------------------------------------
# Simpson's paradox
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Segment:
    name: str
    n_a: int
    mean_a: float
    n_b: int
    mean_b: float


@dataclass(frozen=True)
class SimpsonResult:
    pooled_diff: float
    stratified_diff: float
    segments_up: int
    segments_down: int
    reversal: bool  # every segment points one way, the total points the other
    mix_shift: bool  # the total and the mix-corrected total disagree in sign
    max_share_gap: float  # largest gap between groups in any segment's share

    def to_dict(self) -> dict:
        return asdict(self)


def simpson_check(segments: Sequence[Segment]) -> SimpsonResult:
    """Compare the overall difference with the difference inside segments.

    Simpson's paradox: B can beat A inside *every* segment and still lose
    overall (or the reverse) when the two groups contain different mixes of
    segments. The "stratified" difference re-weights each segment's difference
    by the segment's overall size, which removes the mix effect.
    """
    usable = [s for s in segments if s.n_a > 0 and s.n_b > 0]
    if len(usable) < 2:
        raise StatsError("need at least two segments with users in both groups")
    tot_a = sum(s.n_a for s in usable)
    tot_b = sum(s.n_b for s in usable)
    pooled_a = math.fsum(s.mean_a * s.n_a for s in usable) / tot_a
    pooled_b = math.fsum(s.mean_b * s.n_b for s in usable) / tot_b
    pooled = pooled_b - pooled_a
    total = tot_a + tot_b
    stratified = math.fsum((s.mean_b - s.mean_a) * (s.n_a + s.n_b) / total for s in usable)
    up = sum(1 for s in usable if s.mean_b > s.mean_a)
    down = sum(1 for s in usable if s.mean_b < s.mean_a)
    reversal = (up == len(usable) and pooled < 0.0) or (down == len(usable) and pooled > 0.0)
    mix_shift = pooled * stratified < 0.0
    gap = max(abs(s.n_a / tot_a - s.n_b / tot_b) for s in usable)
    return SimpsonResult(pooled, stratified, up, down, reversal, mix_shift, gap)


# --------------------------------------------------------------------------
# Novelty and primacy
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class NoveltyResult:
    days: int
    slope_per_day: float
    p_value: float
    first_half_lift: float
    second_half_lift: float
    status: str  # "stable", "novelty", "primacy" or "not_enough_days"

    def to_dict(self) -> dict:
        return asdict(self)


def novelty_check(daily_lifts: Sequence[float], alpha: float = 0.05) -> NoveltyResult:
    """Is the treatment effect drifting over the days of the experiment?

    * **Novelty effect**: users click the new thing because it is new; the
      lift starts high and fades. Shipping on the early number overstates it.
    * **Primacy effect**: users need time to learn the new thing; the lift
      starts low (or negative) and grows.

    The check fits a straight line through the daily relative lifts and tests
    whether its slope differs from zero. It needs at least 7 days.
    """
    n = len(daily_lifts)
    if n < 7:
        return NoveltyResult(n, 0.0, 1.0, math.nan, math.nan, "not_enough_days")
    fit = linear_regression(list(range(n)), list(daily_lifts))
    half = n // 2
    first = mean(daily_lifts[:half])
    second = mean(daily_lifts[n - half :])
    status = "stable"
    if fit.p_value < alpha:
        shrinking = abs(second) < abs(first)
        status = "novelty" if shrinking else "primacy"
    return NoveltyResult(n, fit.slope, fit.p_value, first, second, status)


# --------------------------------------------------------------------------
# Too little data
# --------------------------------------------------------------------------

MIN_USERS_PER_GROUP = 100
MIN_EVENTS_PER_GROUP = 10
MIN_DAYS = 7


def sample_warnings(
    n_a: int,
    n_b: int,
    conv_a: int | None = None,
    conv_b: int | None = None,
    days: float | None = None,
) -> list[str]:
    """Plain-English warnings when the data is too thin for the maths to hold."""
    out: list[str] = []
    if min(n_a, n_b) < MIN_USERS_PER_GROUP:
        out.append(
            f"Very small sample: the smaller group has {min(n_a, n_b)} users "
            f"(fewer than {MIN_USERS_PER_GROUP}). Treat every number as a rough guide."
        )
    if conv_a is not None and conv_b is not None:
        fewest = min(conv_a, conv_b, n_a - conv_a, n_b - conv_b)
        if fewest < MIN_EVENTS_PER_GROUP:
            out.append(
                f"Too few conversions (or non-conversions) in one group: {fewest}. "
                f"The z-test needs at least {MIN_EVENTS_PER_GROUP} of each in each group."
            )
    if days is not None and days < MIN_DAYS:
        out.append(
            f"The experiment covers {days:g} day(s), less than one full week. "
            "Weekdays and weekends behave differently, so run whole weeks."
        )
    return out
