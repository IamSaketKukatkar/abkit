import math
import random
from statistics import NormalDist

import pytest

from abkit import accuracy, dist

# Largest disagreement with SciPy allowed per quantity. Probabilities are
# compared by absolute difference and by relative difference (which is the
# strict one far out in the tails); inverses by relative difference.
LIMITS = {
    ("Normal", "CDF"): (1e-15, 1e-11),
    ("Normal", "survival function (p-values)"): (1e-15, 1e-11),
    ("Normal", "inverse CDF"): (None, 1e-12),
    ("Normal", "inverse survival function"): (None, 1e-12),
    ("Student's t", "CDF"): (1e-12, 1e-9),
    ("Student's t", "survival function (p-values)"): (1e-12, 1e-9),
    ("Student's t", "inverse CDF"): (None, 1e-10),
    ("Chi-square", "CDF"): (1e-13, 1e-10),
    ("Chi-square", "survival function (p-values)"): (1e-13, 1e-10),
    ("Chi-square", "inverse CDF"): (None, 1e-11),
    ("Chi-square", "inverse survival function"): (None, 1e-11),
}


@pytest.fixture(scope="module")
def rows(reference):
    return {(r.group, r.quantity): r for r in accuracy.compare(reference)}


@pytest.mark.parametrize("key", sorted(LIMITS))
def test_distribution_matches_scipy(rows, key):
    row = rows[key]
    max_abs, max_rel = LIMITS[key]
    assert row.count > 500
    if max_abs is not None:
        assert row.max_abs <= max_abs
    assert row.max_rel <= max_rel


def test_reference_grid_is_large(rows, reference):
    assert sum(r.count for r in rows.values()) > 30_000
    assert set(reference["versions"]) == {"scipy", "statsmodels", "numpy", "python"}


def test_normal_inverse_matches_stdlib():
    nd = NormalDist()
    rng = random.Random(1)
    for _ in range(2000):
        p = rng.random()
        assert dist.norm_ppf(p) == pytest.approx(nd.inv_cdf(p), rel=1e-12, abs=1e-14)
        assert dist.norm_cdf(dist.norm_ppf(p)) == pytest.approx(p, abs=1e-15)


def test_known_critical_values():
    assert dist.norm_ppf(0.975) == pytest.approx(1.959963984540054, rel=1e-14)
    assert dist.chi2_isf(0.05, 1) == pytest.approx(3.841458820694124, rel=1e-12)
    assert dist.t_isf(0.025, 10) == pytest.approx(2.228138851986274, rel=1e-10)
    # Cauchy (t with 1 degree of freedom) has a closed form.
    assert dist.t_cdf(1.0, 1) == pytest.approx(0.75, abs=1e-15)
    assert dist.t_ppf(0.975, 1) == pytest.approx(math.tan(math.pi * 0.475), rel=1e-12)
    # Chi-square with 2 degrees of freedom is an exponential.
    assert dist.chi2_sf(3.0, 2) == pytest.approx(math.exp(-1.5), rel=1e-14)


def test_tails_do_not_round_to_zero():
    assert 0 < dist.norm_sf(30) < 1e-190
    assert 0 < dist.t_sf(30, 1e5) < 1e-150
    assert 0 < dist.chi2_sf(1000, 5) < 1e-200


def test_symmetry_and_limits():
    for df in (1, 3.5, 30, 1e6):
        for t in (0.0, 0.3, 2.0, 17.0):
            assert dist.t_cdf(-t, df) == pytest.approx(dist.t_sf(t, df), rel=1e-15)
            assert dist.t_cdf(t, df) + dist.t_sf(t, df) == pytest.approx(1.0, abs=1e-15)
    assert dist.t_sf(math.inf, 5) == 0.0
    assert dist.t_sf(-math.inf, 5) == 1.0
    assert dist.chi2_cdf(0.0, 3) == 0.0
    assert dist.chi2_sf(-1.0, 3) == 1.0
    assert dist.norm_ppf(0.0) == -math.inf
    assert dist.norm_ppf(1.0) == math.inf
    assert dist.t_ppf(0.5, 7) == 0.0
    assert dist.chi2_ppf(0.0, 4) == 0.0
    assert dist.chi2_ppf(1.0, 4) == math.inf
    assert dist.t_isf(0.0, 4) == math.inf


def test_cdfs_are_monotonic():
    xs = [i / 10 for i in range(-80, 81)]
    for f in (dist.norm_cdf, lambda x: dist.t_cdf(x, 4), lambda x: dist.chi2_cdf(x + 8, 6)):
        values = [f(x) for x in xs]
        assert all(b >= a for a, b in zip(values, values[1:], strict=False))


def test_inverse_round_trips():
    rng = random.Random(2)
    for _ in range(300):
        p = rng.uniform(1e-6, 1 - 1e-6)
        df = rng.choice([1, 2, 5, 29, 300, 12345.6])
        assert dist.t_cdf(dist.t_ppf(p, df), df) == pytest.approx(p, rel=1e-9)
        assert dist.chi2_cdf(dist.chi2_ppf(p, df), df) == pytest.approx(p, rel=1e-9)


@pytest.mark.parametrize(
    "call",
    [
        lambda: dist.norm_ppf(1.5),
        lambda: dist.norm_ppf(-0.1),
        lambda: dist.norm_isf(2),
        lambda: dist.t_sf(1.0, 0),
        lambda: dist.t_sf(1.0, -3),
        lambda: dist.t_ppf(1.2, 5),
        lambda: dist.chi2_sf(1.0, 0),
        lambda: dist.chi2_ppf(-0.5, 3),
        lambda: dist.chi2_sf(1.0, math.nan),
        lambda: dist.gamma_p(-1, 2),
        lambda: dist.beta_inc(0, 1, 0.5),
        lambda: dist.beta_inc(1, 1, 1.5),
    ],
)
def test_invalid_arguments_raise(call):
    with pytest.raises(ValueError):
        call()


def test_incomplete_functions_basic_identities():
    assert dist.beta_inc(1, 1, 0.3) == pytest.approx(0.3, rel=1e-14)  # uniform
    assert dist.beta_inc(2, 3, 0.0) == 0.0
    assert dist.beta_inc(2, 3, 1.0) == 1.0
    assert dist.gamma_p(1, 2.0) == pytest.approx(1 - math.exp(-2), rel=1e-14)
    assert dist.gamma_p(3, 1.0) + dist.gamma_q(3, 1.0) == pytest.approx(1.0, abs=1e-15)
