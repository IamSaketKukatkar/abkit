"""Looking at results early without cheating: always-valid p-values.

The problem ("peeking"): an ordinary p-value is only honest if you look once,
at a sample size chosen in advance. If you check every day and stop the first
time p < 0.05, you give luck many chances to fool you, and the real
false-positive rate is several times 5%.

The fix implemented here is the **mixture sequential probability ratio test
(mSPRT)** of Johari, Koomen, Pekelis and Walsh, "Peeking at A/B Tests: Why it
matters, and what to do about it" (KDD 2017, doi:10.1145/3097983.3097992).

At every look it computes a likelihood ratio Lambda: how much better the data
is explained by "there is some real effect" (averaged over a bell curve of
plausible effects with standard deviation tau) than by "no effect". The
always-valid p-value is the smallest 1 / Lambda seen so far:

    p_0 = 1,   p_n = min(p_{n-1}, 1 / Lambda_n)            (their eq. 9)

and it stays valid no matter how often you look or when you stop.

For two groups with n users each, their eq. 11 (normal data) and eq. 12
(conversion data) are

    Lambda_n = sqrt(V_n / (V_n + n tau^2))
               * exp( n^2 tau^2 (mean_B - mean_A)^2 / (2 V_n (V_n + n tau^2)) )

with V_n the sum of the two per-user variances. Dividing through by n, this
only depends on V = V_n / n, the variance of the measured difference:

    Lambda = sqrt(V / (V + tau^2)) * exp( tau^2 diff^2 / (2 V (V + tau^2)) )

This module uses the second form with V = var_A / n_A + var_B / n_B, which is
identical to the paper's when the groups are equal and extends it to unequal
groups. As in the paper, variances are plugged in from the data, so validity
is approximate (a central-limit argument), not exact; the simulation study in
docs/SIMULATIONS.md measures how well it holds.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from abkit.stats import StatsError, check_alpha


def msprt_lambda(diff: float, var_diff: float, tau: float) -> float:
    """The mixture likelihood ratio for a measured difference ``diff`` whose
    variance is ``var_diff``, against "no difference"."""
    if tau <= 0.0 or not math.isfinite(tau):
        raise StatsError("tau must be a positive number")
    if var_diff <= 0.0:
        return 1.0  # no information yet (the paper's convention for V_n = 0)
    t2 = tau * tau
    exponent = t2 * diff * diff / (2.0 * var_diff * (var_diff + t2))
    log_lambda = 0.5 * math.log(var_diff / (var_diff + t2)) + exponent
    return math.exp(min(log_lambda, 700.0))


def msprt_interval(diff: float, var_diff: float, tau: float, alpha: float) -> tuple[float, float]:
    """All effect sizes theta the test would *not* reject at this look:
    the set where Lambda(diff - theta) < 1 / alpha."""
    if var_diff <= 0.0:
        return -math.inf, math.inf
    t2 = tau * tau
    radius2 = (
        2.0
        * var_diff
        * (var_diff + t2)
        / t2
        * (math.log(1.0 / alpha) + 0.5 * math.log((var_diff + t2) / var_diff))
    )
    half = math.sqrt(max(radius2, 0.0))
    return diff - half, diff + half


@dataclass(frozen=True)
class Look:
    """What the data looked like at one check (cumulative since the start)."""

    n_a: int
    mean_a: float
    var_a: float
    n_b: int
    mean_b: float
    var_b: float


@dataclass(frozen=True)
class SequentialLook:
    index: int
    n_a: int
    n_b: int
    diff: float
    lambda_: float
    p_always_valid: float
    ci_low: float
    ci_high: float

    def to_dict(self) -> dict:
        return asdict(self)


def msprt_path(looks: Sequence[Look], tau: float, alpha: float = 0.05) -> list[SequentialLook]:
    """Always-valid p-value and confidence interval after each look."""
    check_alpha(alpha)
    out: list[SequentialLook] = []
    p = 1.0
    lo, hi = -math.inf, math.inf
    for i, look in enumerate(looks):
        if look.n_a < 2 or look.n_b < 2:
            lam, diff = 1.0, look.mean_b - look.mean_a
        else:
            diff = look.mean_b - look.mean_a
            var_diff = look.var_a / look.n_a + look.var_b / look.n_b
            lam = msprt_lambda(diff, var_diff, tau)
            a, b = msprt_interval(diff, var_diff, tau, alpha)
            # Intervals only ever shrink: keep the overlap with earlier looks.
            # If luck makes them stop overlapping, keep the newest interval.
            new_lo, new_hi = max(lo, a), min(hi, b)
            lo, hi = (new_lo, new_hi) if new_lo <= new_hi else (a, b)
        p = min(p, 1.0 / lam) if lam > 0.0 else p
        out.append(SequentialLook(i, look.n_a, look.n_b, diff, lam, p, lo, hi))
    return out


def bernoulli_look(conv_a: int, n_a: int, conv_b: int, n_b: int) -> Look:
    """A look made of conversion counts (variance p(1-p), as in eq. 12)."""
    pa = conv_a / n_a if n_a else 0.0
    pb = conv_b / n_b if n_b else 0.0
    return Look(n_a, pa, pa * (1.0 - pa), n_b, pb, pb * (1.0 - pb))


def moments_look(n_a: int, sum_a: float, sumsq_a: float, n_b: int, sum_b: float, sumsq_b: float):
    """A look made of running sums (count, sum, sum of squares) per group."""

    def mv(n: int, s: float, ss: float) -> tuple[float, float]:
        if n < 2:
            return (s / n if n else 0.0), 0.0
        m = s / n
        return m, max((ss - n * m * m) / (n - 1), 0.0)

    ma, va = mv(n_a, sum_a, sumsq_a)
    mb, vb = mv(n_b, sum_b, sumsq_b)
    return Look(n_a, ma, va, n_b, mb, vb)
