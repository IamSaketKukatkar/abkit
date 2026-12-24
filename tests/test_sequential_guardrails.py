import csv
import math
import random
from pathlib import Path

import pytest

from abkit import accuracy, guardrails, sequential, stats
from abkit.sequential import Look

FIXTURES = Path(__file__).parent / "fixtures"


# ---- mSPRT ------------------------------------------------------------------


def paper_eq12(xbar: float, ybar: float, n: int, tau: float) -> float:
    """Johari et al. (KDD 2017), equation 12, typed out literally."""
    v = xbar * (1 - xbar) + ybar * (1 - ybar)
    return math.sqrt(v / (v + n * tau**2)) * math.exp(
        n**2 * tau**2 * (ybar - xbar) ** 2 / (2 * v * (v + n * tau**2))
    )


def paper_eq11(xbar: float, ybar: float, n: int, sigma: float, tau: float) -> float:
    """Equation 11: normal data with common variance sigma^2."""
    s2 = sigma**2
    return math.sqrt(2 * s2 / (2 * s2 + n * tau**2)) * math.exp(
        n**2 * tau**2 * (ybar - xbar) ** 2 / (4 * s2 * (2 * s2 + n * tau**2))
    )


def test_msprt_matches_the_papers_formulas():
    rng = random.Random(1)
    for _ in range(200):
        n = rng.randint(50, 50000)
        x, y = rng.uniform(0.01, 0.6), rng.uniform(0.01, 0.6)
        tau = rng.uniform(0.001, 0.1)
        look = sequential.bernoulli_look(round(x * n), n, round(y * n), n)
        var_diff = look.var_a / n + look.var_b / n
        got = sequential.msprt_lambda(look.mean_b - look.mean_a, var_diff, tau)
        try:
            want = paper_eq12(look.mean_a, look.mean_b, n, tau)
        except OverflowError:  # evidence too strong for a double; abkit caps it
            assert got > 1e300
            continue
        assert got == pytest.approx(want, rel=1e-9)
        sigma = rng.uniform(0.5, 5)
        got = sequential.msprt_lambda(y - x, 2 * sigma**2 / n, tau)
        try:
            assert got == pytest.approx(paper_eq11(x, y, n, sigma, tau), rel=1e-9)
        except OverflowError:
            assert got > 1e300


def test_always_valid_p_only_goes_down_and_interval_only_shrinks():
    rng = random.Random(2)
    looks, ca, cb, n = [], 0, 0, 0
    for _ in range(30):
        n += 500
        ca += stats.binomial_draw(rng, 500, 0.10)
        cb += stats.binomial_draw(rng, 500, 0.13)
        looks.append(sequential.bernoulli_look(ca, n, cb, n))
    path = sequential.msprt_path(looks, tau=0.01)
    ps = [s.p_always_valid for s in path]
    assert ps[0] <= 1.0 and all(b <= a for a, b in zip(ps, ps[1:], strict=False))
    assert ps[-1] < 0.05  # a 30% lift on 15,000 users per group is found
    widths = [s.ci_high - s.ci_low for s in path]
    assert all(b <= a + 1e-12 for a, b in zip(widths, widths[1:], strict=False))
    assert path[-1].ci_low > 0  # the interval excludes "no effect" as well


def test_msprt_interval_matches_the_test():
    # The interval is exactly the set of effects the test would not reject.
    diff, var, tau, alpha = 0.012, 2e-5, 0.01, 0.05
    lo, hi = sequential.msprt_interval(diff, var, tau, alpha)
    for edge in (lo, hi):
        assert sequential.msprt_lambda(diff - edge, var, tau) == pytest.approx(1 / alpha, rel=1e-9)
    assert sequential.msprt_lambda(diff - (lo + hi) / 2, var, tau) < 1 / alpha


def test_msprt_edge_cases():
    assert sequential.msprt_lambda(0.5, 0.0, 0.1) == 1.0  # no variance yet
    assert sequential.msprt_lambda(0.0, 1e-4, 0.01) < 1.0  # no difference: evidence for "same"
    assert math.isfinite(sequential.msprt_lambda(10.0, 1e-12, 1.0))  # no overflow
    empty = sequential.msprt_path([Look(0, 0, 0, 0, 0, 0), Look(1, 1, 0, 1, 0, 0)], 0.01)
    assert [s.p_always_valid for s in empty] == [1.0, 1.0]
    for bad in (0.0, -1.0, math.inf, math.nan):
        with pytest.raises(stats.StatsError):
            sequential.msprt_lambda(0.1, 0.1, bad)
    with pytest.raises(stats.StatsError):
        sequential.msprt_path([], 0.1, alpha=2)


def test_moments_look_matches_direct_statistics():
    a, b = [1.0, 4.0, 4.0, 9.0], [2.0, 2.0, 8.0]
    look = sequential.moments_look(
        len(a), sum(a), sum(v * v for v in a), len(b), sum(b), sum(v * v for v in b)
    )
    assert look.mean_a == stats.mean(a) and look.var_a == pytest.approx(stats.variance(a))
    assert look.mean_b == stats.mean(b) and look.var_b == pytest.approx(stats.variance(b))


def test_peeking_inflates_false_positives_and_msprt_does_not():
    # A small, fast version of the study in docs/SIMULATIONS.md.
    rng = random.Random(3)
    naive = seq = 0
    runs = 400
    for _ in range(runs):
        ca = cb = n = 0
        looks, hit = [], False
        for _day in range(14):
            n += 300
            ca += stats.binomial_draw(rng, 300, 0.1)
            cb += stats.binomial_draw(rng, 300, 0.1)
            hit = hit or stats.two_proportion_ztest(ca, n, cb, n).p_value < 0.05
            looks.append(sequential.bernoulli_look(ca, n, cb, n))
        naive += hit
        seq += sequential.msprt_path(looks, 0.005)[-1].p_always_valid < 0.05
    assert naive / runs > 0.12
    assert seq / runs < 0.05


# ---- SRM ----------------------------------------------------------------------


def test_srm_matches_scipy(reference):
    rows = {(r.group, r.quantity): r for r in accuracy.compare(reference)}
    assert rows[("Sample ratio mismatch", "chi-square statistic")].max_rel < 1e-12
    assert rows[("Sample ratio mismatch", "p-value")].max_rel < 1e-10
    assert rows[("Sample ratio mismatch", "p-value")].count == 300


def test_srm_real_example_cookie_cats():
    res = guardrails.srm_check([44700, 45489])
    assert res.chi2 == pytest.approx(6.9024, abs=1e-4)
    assert res.p_value == pytest.approx(0.008608, abs=1e-6)
    assert res.status == "watch"


def test_srm_statuses_and_planned_split():
    assert guardrails.srm_check([5000, 5010]).status == "ok"
    assert guardrails.srm_check([821588, 815482]).status == "fail"
    assert guardrails.srm_check([9000, 1000], [9, 1]).p_value == 1.0
    assert guardrails.srm_check([9000, 1000]).status == "fail"
    assert guardrails.srm_check([100, 100, 100]).df == 2
    assert guardrails.srm_check([5000, 5150], threshold=0.2).status == "fail"


@pytest.mark.parametrize(
    "args",
    [
        ([10],),
        ([0, 0],),
        ([-1, 5],),
        ([5, 5], [1.0]),
        ([5, 5], [1.0, 0.0]),
        ([5, 5], [1.0, math.inf]),
        ([5, 5], None, 0.0),
        ([5, 5], None, 1.5),
    ],
)
def test_srm_rejects_bad_input(args):
    with pytest.raises(stats.StatsError):
        guardrails.srm_check(*args)


# ---- multiple comparisons -------------------------------------------------------


def test_corrections_match_statsmodels(reference):
    rows = {(r.group, r.quantity): r for r in accuracy.compare(reference)}
    assert rows[("Multiple comparisons", "Benjamini-Hochberg")].max_abs < 1e-14
    assert rows[("Multiple comparisons", "Bonferroni")].max_abs < 1e-14


def test_corrections_basic_properties():
    ps = [0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216]
    bh = guardrails.benjamini_hochberg(ps)
    bf = guardrails.bonferroni(ps)
    assert bh[0] == pytest.approx(0.01) and bf[0] == pytest.approx(0.01)
    assert all(b >= p for b, p in zip(bh, ps, strict=True))
    assert all(f >= b for f, b in zip(bf, bh, strict=True))  # Bonferroni is stricter
    assert sum(b < 0.05 for b in bh) == 2 and sum(f < 0.05 for f in bf) == 1
    assert guardrails.benjamini_hochberg([]) == [] and guardrails.bonferroni([]) == []
    assert guardrails.benjamini_hochberg([0.03]) == [0.03]
    shuffled = [ps[i] for i in (3, 0, 9, 1, 5, 2, 8, 4, 7, 6)]
    assert sorted(guardrails.benjamini_hochberg(shuffled)) == pytest.approx(sorted(bh))
    with pytest.raises(stats.StatsError):
        guardrails.bonferroni([0.5, 1.2])
    with pytest.raises(stats.StatsError):
        guardrails.benjamini_hochberg([-0.1])


# ---- winsorising ----------------------------------------------------------------


def test_winsorize_caps_both_groups_with_one_rule():
    a = [float(i) for i in range(100)]
    b = [float(i) for i in range(99)] + [10000.0]
    res = guardrails.winsorize(a, b, 99)
    assert res.cap == pytest.approx(stats.percentile(sorted(a + b), 99))
    assert max(res.values_a) <= res.cap and max(res.values_b) == res.cap
    assert res.capped_b == 1 and res.capped_a + res.capped_b <= 2
    assert res.values_a[:50] == a[:50]
    for pct in (49, 100, 150, -1):
        with pytest.raises(stats.StatsError):
            guardrails.winsorize(a, b, pct)
    with pytest.raises(stats.StatsError):
        guardrails.winsorize([], b, 99)


# ---- CUPED ----------------------------------------------------------------------


def test_cuped_matches_regression(reference):
    rows = {(r.group, r.quantity): r for r in accuracy.compare(reference)}
    assert rows[("CUPED", "theta")].max_rel < 1e-10
    assert rows[("CUPED", "adjusted difference")].max_rel < 1e-9


def test_cuped_reduces_variance_by_about_rho_squared():
    rng = random.Random(4)
    xa = [rng.gauss(0, 1) for _ in range(4000)]
    xb = [rng.gauss(0, 1) for _ in range(4000)]
    ya = [x + rng.gauss(0, 1) for x in xa]  # correlation 0.707, so about 50%
    yb = [x + rng.gauss(0.1, 1) for x in xb]
    res = guardrails.cuped(ya, xa, yb, xb)
    assert res.correlation == pytest.approx(0.707, abs=0.03)
    assert res.variance_reduction == pytest.approx(0.5, abs=0.04)
    assert res.variance_reduction == pytest.approx(res.correlation**2, abs=1e-3)
    plain_width = res.unadjusted.ci_high - res.unadjusted.ci_low
    assert (res.comparison.ci_high - res.comparison.ci_low) < 0.75 * plain_width
    assert res.comparison.p_value < res.unadjusted.p_value


def test_cuped_with_useless_covariate_changes_nothing_much():
    rng = random.Random(5)
    ya = [rng.gauss(0, 1) for _ in range(500)]
    yb = [rng.gauss(0, 1) for _ in range(500)]
    xa = [rng.gauss(0, 1) for _ in range(500)]
    xb = [rng.gauss(0, 1) for _ in range(500)]
    res = guardrails.cuped(ya, xa, yb, xb)
    assert abs(res.variance_reduction) < 0.02
    assert res.comparison.diff == pytest.approx(res.unadjusted.diff, abs=0.02)


def test_cuped_errors():
    with pytest.raises(stats.StatsError):
        guardrails.cuped([1.0, 2.0, 3.0], [1.0, 2.0], [1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    with pytest.raises(stats.StatsError):
        guardrails.cuped([1.0, 2.0], [1.0, 2.0], [1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    with pytest.raises(stats.StatsError):  # pre-period identical for everyone
        guardrails.cuped([1.0, 2.0, 3.0], [5.0] * 3, [1.0, 2.0, 4.0], [5.0] * 3)


# ---- Simpson's paradox ------------------------------------------------------------


def ucb_segments():
    """Real data: UC Berkeley graduate admissions, 1973 (R's UCBAdmissions)."""
    cells: dict = {}
    with open(FIXTURES / "ucb_admissions.csv", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            cells.setdefault((row["Dept"], row["Gender"]), {})[row["Admit"]] = int(row["Freq"])
    segs = []
    for dept in "ABCDEF":
        m, f = cells[(dept, "Male")], cells[(dept, "Female")]
        nm, nf = sum(m.values()), sum(f.values())
        segs.append(guardrails.Segment(dept, nm, m["Admitted"] / nm, nf, f["Admitted"] / nf))
    return segs


def test_simpson_on_real_berkeley_admissions():
    res = guardrails.simpson_check(ucb_segments())
    assert res.pooled_diff == pytest.approx(0.3035 - 0.4452, abs=1e-4)  # women lower overall
    assert res.stratified_diff > 0.04  # but higher once departments are compared like for like
    assert res.segments_up == 4 and res.segments_down == 2
    assert res.mix_shift is True and res.reversal is False
    assert res.max_share_gap > 0.2


def test_simpson_full_reversal_and_clean_case():
    flipped = guardrails.simpson_check(
        [
            guardrails.Segment("easy", 900, 0.80, 100, 0.85),
            guardrails.Segment("hard", 100, 0.20, 900, 0.25),
        ]
    )
    assert flipped.reversal and flipped.mix_shift and flipped.pooled_diff < 0
    clean = guardrails.simpson_check(
        [
            guardrails.Segment("mobile", 500, 0.10, 500, 0.12),
            guardrails.Segment("desktop", 500, 0.20, 500, 0.23),
        ]
    )
    assert not clean.reversal and not clean.mix_shift
    assert clean.pooled_diff == pytest.approx(clean.stratified_diff)
    with pytest.raises(stats.StatsError):
        guardrails.simpson_check([guardrails.Segment("only", 10, 0.1, 10, 0.2)])
    with pytest.raises(stats.StatsError):
        guardrails.simpson_check(
            [guardrails.Segment("a", 10, 0.1, 0, 0.0), guardrails.Segment("b", 10, 0.1, 10, 0.2)]
        )


# ---- novelty and sample warnings ----------------------------------------------------


def test_novelty_check():
    fading = [0.30 - 0.02 * d + (0.01 if d % 2 else -0.01) for d in range(14)]
    growing = [-0.05 + 0.02 * d + (0.01 if d % 2 else -0.01) for d in range(14)]
    flat = [0.05, 0.07, 0.04, 0.06, 0.05, 0.03, 0.06, 0.05, 0.07, 0.04]
    assert guardrails.novelty_check(fading).status == "novelty"
    assert guardrails.novelty_check(growing).status == "primacy"
    assert guardrails.novelty_check(flat).status == "stable"
    short = guardrails.novelty_check([0.1, 0.2, 0.3])
    assert short.status == "not_enough_days" and short.days == 3


def test_sample_warnings():
    assert guardrails.sample_warnings(5000, 5000, 400, 420, days=14) == []
    out = guardrails.sample_warnings(40, 5000, 3, 400, days=2)
    assert len(out) == 3
    assert "40 users" in out[0] and "conversions" in out[1] and "full week" in out[2]
    assert len(guardrails.sample_warnings(500, 500, 498, 250)) == 1  # too few non-converters
