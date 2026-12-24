"""Probability distributions written from scratch with the standard library.

Everything an A/B test needs comes down to three bell-shaped families:

* the normal distribution (z-tests, power, sample size),
* Student's t distribution (Welch's t-test, regression slopes),
* the chi-square distribution (sample ratio mismatch).

For each one this module gives the CDF ("what share of the curve is to the left
of x"), the survival function SF ("what share is to the right", which is where
p-values come from) and the inverse ("which x has this much to its left").

Numerical methods used, all standard and documented:

* normal CDF/SF: ``math.erfc`` (the complementary error function);
* normal inverse: Peter Acklam's rational approximation (relative error about
  1e-9) polished with two steps of Halley's method, which takes it to the
  limit of double precision;
* chi-square: the regularised incomplete gamma function, by its power series
  when x < a + 1 and by a continued fraction (modified Lentz method) otherwise;
* Student's t: the regularised incomplete beta function, by a continued
  fraction (modified Lentz method);
* t and chi-square inverses: Newton's method kept inside a shrinking bracket,
  falling back to bisection whenever a Newton step would leave the bracket.

The results are checked against SciPy over a large grid in the tests (SciPy is
not needed to run them: the reference values are saved in a fixture file).
"""

from __future__ import annotations

import math
from collections.abc import Callable

_SQRT2 = math.sqrt(2.0)
_SQRT2PI = math.sqrt(2.0 * math.pi)
_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)
_TINY = 1e-300
_EPS = 1e-16
_MAX_ITER = 100_000


# --------------------------------------------------------------------------
# Normal distribution
# --------------------------------------------------------------------------


def norm_pdf(x: float) -> float:
    """Height of the standard normal curve at x."""
    return math.exp(-0.5 * x * x) / _SQRT2PI


def norm_cdf(x: float) -> float:
    """P(Z <= x) for a standard normal Z."""
    return 0.5 * math.erfc(-x / _SQRT2)


def norm_sf(x: float) -> float:
    """P(Z > x). Accurate far out in the tail, where 1 - cdf would round to 0."""
    return 0.5 * math.erfc(x / _SQRT2)


_ACKLAM_A = (
    -3.969683028665376e01,
    2.209460984245205e02,
    -2.759285104469687e02,
    1.383577518672690e02,
    -3.066479806614716e01,
    2.506628277459239e00,
)
_ACKLAM_B = (
    -5.447609879822406e01,
    1.615858368580409e02,
    -1.556989798598866e02,
    6.680131188771972e01,
    -1.328068155288572e01,
)
_ACKLAM_C = (
    -7.784894002430293e-03,
    -3.223964580411365e-01,
    -2.400758277161838e00,
    -2.549732539343734e00,
    4.374664141464968e00,
    2.938163982698783e00,
)
_ACKLAM_D = (
    7.784695709041462e-03,
    3.224671290700398e-01,
    2.445134137142996e00,
    3.754408661907416e00,
)


def _norm_ppf_lower(p: float) -> float:
    """Inverse normal CDF for 0 < p <= 0.5 (so the answer is <= 0)."""
    a, b, c, d = _ACKLAM_A, _ACKLAM_B, _ACKLAM_C, _ACKLAM_D
    if p < 0.02425:
        q = math.sqrt(-2.0 * math.log(p))
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    else:
        q = p - 0.5
        r = q * q
        x = (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
            * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    # Halley's method: a Newton step with a curvature correction.
    for _ in range(2):
        err = norm_cdf(x) - p
        if err == 0.0:
            break
        u = err * _SQRT2PI * math.exp(0.5 * x * x)
        x -= u / (1.0 + 0.5 * x * u)
    return x


def norm_ppf(p: float) -> float:
    """Inverse of the normal CDF: the x with P(Z <= x) = p."""
    if not 0.0 <= p <= 1.0:
        raise ValueError("p must be between 0 and 1")
    if p == 0.0:
        return -math.inf
    if p == 1.0:
        return math.inf
    if p <= 0.5:
        return _norm_ppf_lower(p)
    return -_norm_ppf_lower(1.0 - p)


def norm_isf(q: float) -> float:
    """Inverse of the normal SF: the x with P(Z > x) = q."""
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must be between 0 and 1")
    if q == 0.0:
        return math.inf
    if q == 1.0:
        return -math.inf
    if q <= 0.5:
        return -_norm_ppf_lower(q)
    return _norm_ppf_lower(1.0 - q)


# --------------------------------------------------------------------------
# Helpers for the gamma function with large arguments
# --------------------------------------------------------------------------


def _stirling_tail(z: float) -> float:
    """lgamma(z) - [(z - 1/2) ln z - z + ln(2 pi)/2], for z >= 30."""
    z2 = z * z
    return (1.0 / 12.0 - (1.0 / 360.0 - (1.0 / 1260.0 - 1.0 / (1680.0 * z2)) / z2) / z2) / z


def _lgamma_diff(a: float, b: float) -> float:
    """lgamma(a + b) - lgamma(a) without the rounding loss of subtracting two
    huge numbers when a is large."""
    if a < 30.0:
        return math.lgamma(a + b) - math.lgamma(a)
    return (
        (a - 0.5) * math.log1p(b / a)
        + b * math.log(a + b)
        - b
        + _stirling_tail(a + b)
        - _stirling_tail(a)
    )


def _log_beta(a: float, b: float) -> float:
    """ln B(a, b) = lgamma(a) + lgamma(b) - lgamma(a + b)."""
    if a < b:
        a, b = b, a
    return math.lgamma(b) - _lgamma_diff(a, b)


def _log_gamma_prefactor(a: float, x: float) -> float:
    """ln( x^a e^-x / Gamma(a) ), accurate for large a."""
    if a < 30.0:
        return a * math.log(x) - x - math.lgamma(a)
    u = x / a
    d = u - 1.0
    phi = d - math.log1p(d) if abs(d) < 0.5 else d - math.log(u)
    return -a * phi + 0.5 * math.log(a) - _HALF_LOG_2PI - _stirling_tail(a)


# --------------------------------------------------------------------------
# Regularised incomplete gamma function  ->  chi-square
# --------------------------------------------------------------------------


def _gamma_series(a: float, x: float) -> float:
    """P(a, x) by its power series; converges fast when x < a + 1."""
    term = 1.0 / a
    total = term
    ap = a
    for _ in range(_MAX_ITER):
        ap += 1.0
        term *= x / ap
        total += term
        if abs(term) < abs(total) * _EPS:
            break
    return total * math.exp(_log_gamma_prefactor(a, x))


def _gamma_contfrac(a: float, x: float) -> float:
    """Q(a, x) = 1 - P(a, x) by a continued fraction (modified Lentz)."""
    b = x + 1.0 - a
    c = 1.0 / _TINY
    d = 1.0 / b if b != 0.0 else 1.0 / _TINY
    h = d
    for i in range(1, _MAX_ITER):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < _TINY:
            d = _TINY
        c = b + an / c
        if abs(c) < _TINY:
            c = _TINY
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < _EPS:
            break
    return h * math.exp(_log_gamma_prefactor(a, x))


def gamma_p(a: float, x: float) -> float:
    """Regularised lower incomplete gamma function P(a, x)."""
    if a <= 0.0:
        raise ValueError("a must be positive")
    if x <= 0.0:
        return 0.0
    if x < a + 1.0:
        return min(1.0, _gamma_series(a, x))
    return max(0.0, 1.0 - _gamma_contfrac(a, x))


def gamma_q(a: float, x: float) -> float:
    """Regularised upper incomplete gamma function Q(a, x) = 1 - P(a, x)."""
    if a <= 0.0:
        raise ValueError("a must be positive")
    if x <= 0.0:
        return 1.0
    if x < a + 1.0:
        return max(0.0, 1.0 - _gamma_series(a, x))
    return min(1.0, _gamma_contfrac(a, x))


def _check_df(df: float) -> None:
    if not (df > 0.0 and math.isfinite(df)):
        raise ValueError("degrees of freedom must be a positive number")


def chi2_cdf(x: float, df: float) -> float:
    """P(X <= x) for a chi-square variable with df degrees of freedom."""
    _check_df(df)
    return gamma_p(0.5 * df, 0.5 * x)


def chi2_sf(x: float, df: float) -> float:
    """P(X > x): the p-value of a chi-square statistic."""
    _check_df(df)
    return gamma_q(0.5 * df, 0.5 * x)


def chi2_pdf(x: float, df: float) -> float:
    _check_df(df)
    if x <= 0.0:
        return 0.0
    a = 0.5 * df
    return math.exp(_log_gamma_prefactor(a, 0.5 * x)) / x


# --------------------------------------------------------------------------
# Regularised incomplete beta function  ->  Student's t
# --------------------------------------------------------------------------


def _beta_contfrac(a: float, b: float, x: float, y: float) -> float:
    """Continued fraction for the incomplete beta function (modified Lentz).
    ``y`` is 1 - x."""
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    # The first term is 1 - (a+b)x/(a+1). When x is close to 1 and a is large
    # that is a difference of two nearly equal numbers, so it is rewritten in
    # terms of y, which is the small, exactly known quantity.
    d = (1.0 - b + qab * y) / qap if y < 0.5 else 1.0 - qab * x / qap
    if abs(d) < _TINY:
        d = _TINY
    d = 1.0 / d
    h = d
    for m in range(1, _MAX_ITER):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < _TINY:
            d = _TINY
        c = 1.0 + aa / c
        if abs(c) < _TINY:
            c = _TINY
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < _TINY:
            d = _TINY
        c = 1.0 + aa / c
        if abs(c) < _TINY:
            c = _TINY
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < _EPS:
            break
    return h


def _beta_inc(a: float, b: float, x: float, y: float) -> float:
    """Regularised incomplete beta I_x(a, b). ``y`` must be 1 - x, passed in
    separately so the caller can compute it without rounding loss."""
    if x <= 0.0:
        return 0.0
    if y <= 0.0:
        return 1.0
    # ln(x) for x close to 1 is taken from y (and the other way round), since
    # log(0.999999...) throws away most of the digits that matter.
    log_x = math.log1p(-y) if y < 0.5 else math.log(x)
    log_y = math.log1p(-x) if x < 0.5 else math.log(y)
    log_front = a * log_x + b * log_y - _log_beta(a, b)
    if x < (a + 1.0) / (a + b + 2.0):
        return min(1.0, math.exp(log_front) * _beta_contfrac(a, b, x, y) / a)
    return max(0.0, 1.0 - math.exp(log_front) * _beta_contfrac(b, a, y, x) / b)


def beta_inc(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta function I_x(a, b) for 0 <= x <= 1."""
    if a <= 0.0 or b <= 0.0:
        raise ValueError("a and b must be positive")
    if not 0.0 <= x <= 1.0:
        raise ValueError("x must be between 0 and 1")
    return _beta_inc(a, b, x, 1.0 - x)


def t_sf(t: float, df: float) -> float:
    """P(T > t) for Student's t with df degrees of freedom."""
    _check_df(df)
    if t == 0.0:
        return 0.5
    if math.isinf(t):
        return 0.0 if t > 0 else 1.0
    t2 = t * t
    x = df / (df + t2)  # share of the "df" part
    y = t2 / (df + t2)  # share of the "t squared" part; x + y = 1
    if t2 < 1.0 or (t2 < 6.25 and df > 100.0):
        # Near the centre the tail is large, so going through the central
        # area (a continued fraction in y, the small, exactly known quantity)
        # is accurate. Further out it would be 0.5 - 0.4999..., which loses
        # digits, so the tail is computed directly instead.
        a, b = 0.5, 0.5 * df
        log_front = a * math.log(y) + b * math.log1p(-y) - _log_beta(a, b)
        upper = 0.5 - 0.5 * math.exp(log_front) * _beta_contfrac(a, b, y, x) / a
    else:
        upper = 0.5 * _beta_inc(0.5 * df, 0.5, x, y)
    return upper if t > 0 else 1.0 - upper


def t_cdf(t: float, df: float) -> float:
    """P(T <= t) for Student's t with df degrees of freedom."""
    return t_sf(-t, df)


def t_pdf(t: float, df: float) -> float:
    _check_df(df)
    return math.exp(
        _lgamma_diff(0.5 * df, 0.5)
        - 0.5 * math.log(df * math.pi)
        - 0.5 * (df + 1.0) * math.log1p(t * t / df)
    )


# --------------------------------------------------------------------------
# Inverses of t and chi-square: Newton's method inside a bracket
# --------------------------------------------------------------------------


def _solve_decreasing(
    f: Callable[[float], float],
    slope: Callable[[float], float],
    target: float,
    start: float,
    lo: float,
    hi: float,
) -> float:
    """Find x in [lo, hi] with f(x) = target, where f is decreasing.

    ``slope(x)`` is -f'(x) (a density, so it is >= 0). Newton's method is used
    while it stays inside the bracket; otherwise the bracket is halved.
    """
    x = min(max(start, lo), hi)
    for _ in range(100):
        fx = f(x)
        if abs(fx - target) <= 2e-16 * abs(target):
            return x
        if fx > target:
            lo = x
        elif fx < target:
            hi = x
        else:
            return x
        dens = slope(x)
        new = x + (fx - target) / dens if dens > 0.0 else math.nan
        if not (lo < new < hi):
            # Halve the bracket. When it spans many orders of magnitude,
            # halve it on a log scale so tiny answers are reached quickly.
            if lo > 0.0 and hi > 4.0 * lo:
                new = math.sqrt(lo * hi)
            elif lo == 0.0 and hi > 0.0:
                new = hi * 1e-3
            else:
                new = 0.5 * (lo + hi)
        if abs(new - x) <= 1e-14 * abs(new):
            return new
        x = new
    return x


def t_isf(q: float, df: float) -> float:
    """The t with P(T > t) = q."""
    _check_df(df)
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must be between 0 and 1")
    if q == 0.0:
        return math.inf
    if q == 1.0:
        return -math.inf
    if q == 0.5:
        return 0.0
    if q > 0.5:
        return -t_isf(1.0 - q, df)
    # Starting guess: the normal answer stretched by the first-order
    # Cornish-Fisher correction for heavier tails.
    z = norm_isf(q)
    start = z + (z**3 + z) / (4.0 * df)
    hi = max(2.0 * start, 1.0)
    while t_sf(hi, df) > q:
        hi *= 4.0
        if hi > 1e300:
            return math.inf
    return _solve_decreasing(lambda t: t_sf(t, df), lambda t: t_pdf(t, df), q, start, 0.0, hi)


def t_ppf(p: float, df: float) -> float:
    """Inverse of the t CDF: the t with P(T <= t) = p."""
    if not 0.0 <= p <= 1.0:
        raise ValueError("p must be between 0 and 1")
    return -t_isf(p, df)


def chi2_isf(q: float, df: float) -> float:
    """The x with P(X > x) = q."""
    _check_df(df)
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must be between 0 and 1")
    if q == 0.0:
        return math.inf
    if q == 1.0:
        return 0.0
    # Wilson-Hilferty: a chi-square is close to a cubed normal.
    z = norm_isf(q)
    c = 2.0 / (9.0 * df)
    start = df * max(1.0 - c + z * math.sqrt(c), 1e-3) ** 3
    hi = max(2.0 * start, df + 10.0)
    while chi2_sf(hi, df) > q:
        hi *= 2.0
    return _solve_decreasing(lambda x: chi2_sf(x, df), lambda x: chi2_pdf(x, df), q, start, 0.0, hi)


def chi2_ppf(p: float, df: float) -> float:
    """Inverse of the chi-square CDF: the x with P(X <= x) = p."""
    _check_df(df)
    if not 0.0 <= p <= 1.0:
        raise ValueError("p must be between 0 and 1")
    if p == 0.0:
        return 0.0
    if p == 1.0:
        return math.inf
    if p > 0.5:
        return chi2_isf(1.0 - p, df)
    z = norm_ppf(p)
    c = 2.0 / (9.0 * df)
    start = df * max(1.0 - c + z * math.sqrt(c), 1e-3) ** 3
    # Deep in the lower tail the CDF is close to its first series term,
    # (x/2)^a / Gamma(a + 1), which can be inverted exactly.
    a = 0.5 * df
    tail_start = 2.0 * math.exp((math.log(p) + math.lgamma(a + 1.0)) / a)
    if tail_start < 0.2 * df:
        start = tail_start
    hi = max(2.0 * start, df + 10.0)
    # Solve on the lower tail directly: 1 - cdf is decreasing in x.
    return _solve_decreasing(
        lambda x: -chi2_cdf(x, df), lambda x: chi2_pdf(x, df), -p, start, 0.0, hi
    )
