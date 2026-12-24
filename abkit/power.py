"""Planning an experiment: power, minimum detectable effect, sample size, days.

Plain-English glossary:

* **alpha** (default 0.05): how often we accept being fooled by luck when
  there is no real difference.
* **power** (default 0.80): how often the test notices a real difference of
  the size we care about. 80% power means we miss it one time in five.
* **minimum detectable effect (MDE)**: the smallest real difference the
  experiment can reliably notice. Smaller effects need many more users:
  halving the MDE needs about four times the sample.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from abkit import dist
from abkit.stats import StatsError, check_alpha


def _check_power(power: float) -> None:
    if not (0.0 < power < 1.0):
        raise StatsError("power must be between 0 and 1 (for example 0.8)")


def _check_ratio(ratio: float) -> None:
    if not (ratio > 0.0 and math.isfinite(ratio)):
        raise StatsError("the group size ratio must be a positive number")


def _check_rate(p: float, name: str) -> None:
    if not (0.0 < p < 1.0):
        raise StatsError(f"{name} must be strictly between 0 and 1")


def _prop_sds(p_a: float, p_b: float, ratio: float) -> tuple[float, float]:
    """Standard deviations (per square root of n_a) of the difference in rates:
    under "no difference" (pooled rate) and under the real rates."""
    pooled = (p_a + ratio * p_b) / (1.0 + ratio)
    sd_null = math.sqrt(pooled * (1.0 - pooled) * (1.0 + 1.0 / ratio))
    sd_alt = math.sqrt(p_a * (1.0 - p_a) + p_b * (1.0 - p_b) / ratio)
    return sd_null, sd_alt


def power_proportions(
    p_a: float, p_b: float, n_a: float, ratio: float = 1.0, alpha: float = 0.05
) -> float:
    """Chance a two-sided two-proportion z-test detects rates p_a versus p_b.

    ``n_a`` users in A and ``ratio * n_a`` in B. Both tails are counted.
    """
    check_alpha(alpha)
    _check_ratio(ratio)
    _check_rate(p_a, "the baseline rate")
    _check_rate(p_b, "the treatment rate")
    if n_a <= 0:
        raise StatsError("the sample size must be positive")
    sd_null, sd_alt = _prop_sds(p_a, p_b, ratio)
    crit = dist.norm_isf(alpha / 2.0) * sd_null / sd_alt
    shift = (p_b - p_a) * math.sqrt(n_a) / sd_alt
    return dist.norm_sf(crit - shift) + dist.norm_cdf(-crit - shift)


def sample_size_proportions(
    p_a: float, p_b: float, power: float = 0.8, ratio: float = 1.0, alpha: float = 0.05
) -> float:
    """Users needed in group A (group B gets ``ratio`` times as many).

        n_a = ( z_alpha/2 * sd_null + z_power * sd_alt )^2 / (p_b - p_a)^2

    Returned as a float; round up before using it.
    """
    check_alpha(alpha)
    _check_power(power)
    _check_ratio(ratio)
    _check_rate(p_a, "the baseline rate")
    _check_rate(p_b, "the treatment rate")
    if p_a == p_b:
        raise StatsError("the two rates are equal, so there is no effect to detect")
    sd_null, sd_alt = _prop_sds(p_a, p_b, ratio)
    top = dist.norm_isf(alpha / 2.0) * sd_null + dist.norm_ppf(power) * sd_alt
    return (max(top, 0.0) / (p_b - p_a)) ** 2


def mde_proportions(
    p_a: float, n_a: float, power: float = 0.8, ratio: float = 1.0, alpha: float = 0.05
) -> float:
    """Smallest absolute increase over p_a that n_a users per group can detect
    with the given power (found by bisection on the power formula)."""
    check_alpha(alpha)
    _check_power(power)
    _check_ratio(ratio)
    _check_rate(p_a, "the baseline rate")
    if n_a <= 0:
        raise StatsError("the sample size must be positive")
    lo, hi = 0.0, 1.0 - p_a
    if power_proportions(p_a, p_a + hi * (1 - 1e-12), n_a, ratio, alpha) < power:
        return math.nan  # even the largest possible lift cannot be detected
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mid in (lo, hi):
            break
        if power_proportions(p_a, p_a + mid, n_a, ratio, alpha) < power:
            lo = mid
        else:
            hi = mid
    return hi


def power_means(
    delta: float, sd: float, n_a: float, ratio: float = 1.0, alpha: float = 0.05
) -> float:
    """Chance a two-sided z-test detects a difference ``delta`` between two
    averages whose per-user standard deviation is ``sd``."""
    check_alpha(alpha)
    _check_ratio(ratio)
    if sd <= 0.0:
        raise StatsError("the standard deviation must be positive")
    if n_a <= 0:
        raise StatsError("the sample size must be positive")
    crit = dist.norm_isf(alpha / 2.0)
    shift = delta / (sd * math.sqrt(1.0 / n_a + 1.0 / (ratio * n_a)))
    return dist.norm_sf(crit - shift) + dist.norm_cdf(-crit - shift)


def sample_size_means(
    delta: float, sd: float, power: float = 0.8, ratio: float = 1.0, alpha: float = 0.05
) -> float:
    """Users needed in group A to detect a difference ``delta`` in an average:

    n_a = (1 + 1/ratio) * (z_alpha/2 + z_power)^2 * sd^2 / delta^2
    """
    check_alpha(alpha)
    _check_power(power)
    _check_ratio(ratio)
    if sd <= 0.0:
        raise StatsError("the standard deviation must be positive")
    if delta == 0.0:
        raise StatsError("the effect is zero, so there is nothing to detect")
    z = dist.norm_isf(alpha / 2.0) + dist.norm_ppf(power)
    return (1.0 + 1.0 / ratio) * (max(z, 0.0) * sd / delta) ** 2


def mde_means(
    sd: float, n_a: float, power: float = 0.8, ratio: float = 1.0, alpha: float = 0.05
) -> float:
    """Smallest absolute difference in an average that can be detected."""
    check_alpha(alpha)
    _check_power(power)
    _check_ratio(ratio)
    if sd <= 0.0:
        raise StatsError("the standard deviation must be positive")
    if n_a <= 0:
        raise StatsError("the sample size must be positive")
    z = dist.norm_isf(alpha / 2.0) + dist.norm_ppf(power)
    return z * sd * math.sqrt(1.0 / n_a + 1.0 / (ratio * n_a))


@dataclass(frozen=True)
class Plan:
    kind: str  # "conversion" or "mean"
    baseline: float
    mde_relative: float
    mde_absolute: float
    alpha: float
    power: float
    ratio: float
    n_control: int
    n_treatment: int
    n_total: int
    daily_users: float | None
    days: int | None
    weeks_rounded_days: int | None

    def to_dict(self) -> dict:
        return asdict(self)


def plan_experiment(
    baseline: float,
    mde_relative: float,
    *,
    sd: float | None = None,
    power: float = 0.8,
    alpha: float = 0.05,
    ratio: float = 1.0,
    daily_users: float | None = None,
) -> Plan:
    """Sample size and duration for a planned experiment.

    ``baseline`` is the control conversion rate, or the control average when
    ``sd`` (the per-user standard deviation) is given. ``mde_relative`` is the
    smallest relative change worth detecting (0.05 means 5%).
    ``daily_users`` is the number of new users entering the experiment per
    day, across both groups.
    """
    if mde_relative == 0.0 or not math.isfinite(mde_relative):
        raise StatsError("the minimum detectable effect must be a non-zero number")
    if daily_users is not None and daily_users <= 0:
        raise StatsError("daily users must be positive")
    delta = baseline * mde_relative
    if sd is None:
        _check_rate(baseline, "the baseline rate")
        if not (0.0 < baseline + delta < 1.0):
            raise StatsError("baseline plus the effect must stay between 0 and 1")
        n_a = sample_size_proportions(baseline, baseline + delta, power, ratio, alpha)
        kind = "conversion"
    else:
        if baseline <= 0.0:
            raise StatsError("the baseline average must be positive")
        n_a = sample_size_means(delta, sd, power, ratio, alpha)
        kind = "mean"
    n_control = max(2, math.ceil(n_a))
    n_treatment = max(2, math.ceil(n_a * ratio))
    total = n_control + n_treatment
    days = weeks = None
    if daily_users is not None:
        days = max(1, math.ceil(total / daily_users))
        weeks = 7 * math.ceil(days / 7)
    return Plan(
        kind=kind,
        baseline=baseline,
        mde_relative=mde_relative,
        mde_absolute=delta,
        alpha=alpha,
        power=power,
        ratio=ratio,
        n_control=n_control,
        n_treatment=n_treatment,
        n_total=total,
        daily_users=daily_users,
        days=days,
        weeks_rounded_days=weeks,
    )
