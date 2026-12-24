import math
import random

import pytest

from abkit import accuracy, power, stats

LIMITS = {
    ("Two-proportion z-test", "z statistic"): 1e-12,
    ("Two-proportion z-test", "p-value"): 1e-10,
    ("Two-proportion z-test", "95% interval ends"): 1e-10,
    ("Welch's t-test", "t statistic"): 1e-12,
    ("Welch's t-test", "degrees of freedom"): 1e-12,
    ("Welch's t-test", "p-value"): 1e-10,
    ("Welch's t-test", "95% interval ends"): 1e-9,
    ("Power, conversion", "power"): 1e-12,
    ("Power, conversion", "sample size"): 1e-12,
    ("Power, averages", "power"): 1e-12,
    # statsmodels solves this one numerically; abkit uses the closed form,
    # which leaves out the (tiny) chance of a significant result in the
    # wrong direction. They differ in the fifth significant digit.
    ("Power, averages", "sample size"): 2e-4,
    ("Trend line (novelty check)", "slope and its standard error"): 1e-11,
    ("Trend line (novelty check)", "p-value"): 1e-10,
    ("Winsorising", "percentile cap"): 1e-12,
    ("Ratio metric (delta method)", "ratio"): 1e-12,
    ("Ratio metric (delta method)", "variance"): 1e-11,
}


@pytest.fixture(scope="module")
def rows(reference):
    return {(r.group, r.quantity): r for r in accuracy.compare(reference)}


@pytest.mark.parametrize("key", sorted(LIMITS))
def test_matches_reference_library(rows, key):
    assert rows[key].count >= 25
    assert rows[key].max_rel <= LIMITS[key]


def test_ztest_real_example_cookie_cats():
    # Real counts from the Cookie Cats experiment (7-day retention).
    res = stats.two_proportion_ztest(8502, 44700, 8279, 45489)
    assert res.mean_a == pytest.approx(0.190201, abs=1e-6)
    assert res.mean_b == pytest.approx(0.182000, abs=1e-6)
    assert res.p_value == pytest.approx(0.0016, abs=1e-4)
    assert res.ci_high < 0 < res.lift_ci_high + 1  # treatment is lower
    assert res.lift == pytest.approx(-0.0431, abs=1e-4)


def test_ztest_degenerate_and_invalid():
    res = stats.two_proportion_ztest(0, 100, 0, 100)
    assert res.p_value == 1.0 and res.diff == 0.0 and res.lift is None
    assert stats.two_proportion_ztest(100, 100, 100, 100).p_value == 1.0
    for args in [(5, 0, 1, 10), (11, 10, 1, 10), (-1, 10, 1, 10), (1, 10, 1, -5)]:
        with pytest.raises(stats.StatsError):
            stats.two_proportion_ztest(*args)
    with pytest.raises(stats.StatsError):
        stats.two_proportion_ztest(1, 10, 1, 10, alpha=0)
    with pytest.raises(stats.StatsError):
        stats.two_proportion_ztest(1, 10, 1, 10, alpha=1.0)


def test_welch_edge_cases():
    same = stats.welch_ttest([3.0, 3.0, 3.0], [3.0, 3.0])
    assert same.p_value == 1.0 and same.ci_low == same.ci_high == 0.0
    with pytest.raises(stats.StatsError):
        stats.welch_ttest([1.0], [1.0, 2.0])
    with pytest.raises(stats.StatsError):
        stats.welch_from_stats(1, -1, 5, 1, 1, 5)
    res = stats.welch_ttest([1.0, 2.0, 3.0, 4.0], [11.0, 12.0, 13.0, 14.0])
    assert res.diff == 10.0 and res.p_value < 0.001 and res.ci_low < 10 < res.ci_high


def test_binomial_draw_is_exact_in_distribution():
    rng = random.Random(4)
    for n, p in [(50, 0.1), (200, 0.5), (30, 0.93), (1000, 0.003)]:
        draws = [stats.binomial_draw(rng, n, p) for _ in range(20000)]
        assert all(0 <= d <= n for d in draws)
        mean = sum(draws) / len(draws)
        var = sum((d - mean) ** 2 for d in draws) / len(draws)
        se_mean = math.sqrt(n * p * (1 - p) / len(draws))
        assert abs(mean - n * p) < 5 * se_mean
        assert var == pytest.approx(n * p * (1 - p), rel=0.08)
    assert stats.binomial_draw(rng, 10, 0.0) == 0
    assert stats.binomial_draw(rng, 10, 1.0) == 10
    assert stats.binomial_draw(rng, 0, 0.5) == 0


def test_bootstrap_is_seeded_and_agrees_with_welch():
    rng = random.Random(5)
    a = [rng.lognormvariate(3, 1) if rng.random() < 0.15 else 0.0 for _ in range(3000)]
    b = [rng.lognormvariate(3.2, 1) if rng.random() < 0.15 else 0.0 for _ in range(3000)]
    one = stats.bootstrap_diff(a, b, 1000, seed=9)
    two = stats.bootstrap_diff(a, b, 1000, seed=9)
    other = stats.bootstrap_diff(a, b, 1000, seed=10)
    assert one == two
    assert one.ci_low != other.ci_low
    welch = stats.welch_ttest(a, b)
    width = welch.ci_high - welch.ci_low
    assert one.ci_low == pytest.approx(welch.ci_low, abs=0.15 * width)
    assert one.ci_high == pytest.approx(welch.ci_high, abs=0.15 * width)
    assert one.ci_low < one.diff < one.ci_high
    assert one.lift_ci_low < one.lift < one.lift_ci_high


def test_bootstrap_dense_data_and_errors():
    rng = random.Random(6)
    a = [rng.gauss(10, 2) for _ in range(400)]
    b = [rng.gauss(11, 2) for _ in range(400)]
    res = stats.bootstrap_diff(a, b, 500, seed=1)
    assert res.ci_low > 0 and res.p_value < 0.01
    zeros = stats.bootstrap_diff([0.0] * 50, [0.0] * 50, 200)
    assert zeros.diff == 0 and zeros.lift is None and zeros.p_value == 1.0
    with pytest.raises(stats.StatsError):
        stats.bootstrap_diff([1.0], [1.0, 2.0])
    with pytest.raises(stats.StatsError):
        stats.bootstrap_diff([1.0, 2.0], [1.0, 2.0], n_boot=10)


def test_delta_ratio_reduces_to_a_mean_test_when_denominator_is_one():
    rng = random.Random(7)
    a = [float(rng.random() < 0.2) for _ in range(2000)]
    b = [float(rng.random() < 0.25) for _ in range(2000)]
    ones = [1.0] * 2000
    ratio = stats.delta_ratio_test(a, ones, b, ones)
    welch = stats.welch_ttest(a, b)
    assert ratio.diff == pytest.approx(welch.diff)
    assert ratio.se == pytest.approx(welch.se, rel=1e-12)


def test_delta_ratio_is_wider_than_the_naive_test_for_clustered_data():
    rng = random.Random(8)

    def group():
        num, den = [], []
        for _ in range(800):
            views = rng.randint(1, 20)
            rate = rng.betavariate(1, 4)
            num.append(float(sum(rng.random() < rate for _ in range(views))))
            den.append(float(views))
        return num, den

    na, da = group()
    nb, db = group()
    delta = stats.delta_ratio_test(na, da, nb, db)
    naive = stats.two_proportion_ztest(int(sum(na)), int(sum(da)), int(sum(nb)), int(sum(db)))
    assert delta.se > 1.3 * naive.se


def test_delta_ratio_errors():
    with pytest.raises(stats.StatsError):
        stats.ratio_mean_var([1.0, 2.0], [1.0])
    with pytest.raises(stats.StatsError):
        stats.ratio_mean_var([1.0, 2.0], [0.0, 0.0])
    with pytest.raises(stats.StatsError):
        stats.ratio_mean_var([1.0], [1.0])


def test_relative_lift_interval_covers_truth_in_simulation():
    rng = random.Random(9)
    true_lift, hits, runs = 0.10, 0, 400
    for _ in range(runs):
        ca = stats.binomial_draw(rng, 4000, 0.20)
        cb = stats.binomial_draw(rng, 4000, 0.22)
        res = stats.two_proportion_ztest(ca, 4000, cb, 4000)
        hits += res.lift_ci_low <= true_lift <= res.lift_ci_high
    assert 0.92 <= hits / runs <= 0.98


def test_percentile_and_helpers():
    assert stats.percentile([1.0], 99) == 1.0
    assert stats.percentile([1.0, 2.0, 3.0, 4.0], 50) == 2.5
    assert stats.percentile([1.0, 2.0, 3.0, 4.0], 0) == 1.0
    assert stats.percentile([1.0, 2.0, 3.0, 4.0], 100) == 4.0
    with pytest.raises(stats.StatsError):
        stats.percentile([], 50)
    with pytest.raises(stats.StatsError):
        stats.percentile([1.0], 101)
    with pytest.raises(stats.StatsError):
        stats.mean([])
    with pytest.raises(stats.StatsError):
        stats.variance([1.0])
    with pytest.raises(stats.StatsError):
        stats.covariance([1.0, 2.0], [1.0])


def test_linear_regression_edge_cases():
    flat = stats.linear_regression([0, 1, 2, 3], [5, 5, 5, 5])
    assert flat.slope == 0 and flat.p_value == 1.0
    perfect = stats.linear_regression([0, 1, 2, 3], [1, 3, 5, 7])
    assert perfect.slope == pytest.approx(2) and perfect.p_value == 0.0
    with pytest.raises(stats.StatsError):
        stats.linear_regression([1, 2], [1, 2])
    with pytest.raises(stats.StatsError):
        stats.linear_regression([1, 1, 1], [1, 2, 3])
    with pytest.raises(stats.StatsError):
        stats.linear_regression([1, 2, 3], [1, 2])


def test_power_mde_and_sample_size_are_consistent():
    n = power.sample_size_proportions(0.10, 0.105, 0.8)
    assert power.power_proportions(0.10, 0.105, n) == pytest.approx(0.8, abs=1e-4)
    assert power.mde_proportions(0.10, n, 0.8) == pytest.approx(0.005, rel=1e-3)
    n_mean = power.sample_size_means(0.5, 4.0, 0.9)
    assert power.power_means(0.5, 4.0, n_mean) == pytest.approx(0.9, abs=1e-4)
    assert power.mde_means(4.0, n_mean, 0.9) == pytest.approx(0.5, rel=1e-9)
    # Halving the effect needs about four times the sample.
    assert power.sample_size_means(0.25, 4.0, 0.9) == pytest.approx(4 * n_mean)
    assert math.isnan(power.mde_proportions(0.5, 2, 0.8))


def test_plan_experiment():
    plan = power.plan_experiment(0.10, 0.05, daily_users=5000)
    assert plan.kind == "conversion"
    assert plan.n_control == plan.n_treatment == 57763
    assert plan.days == 24 and plan.weeks_rounded_days == 28
    uneven = power.plan_experiment(0.10, 0.05, ratio=0.25)
    assert uneven.n_treatment == pytest.approx(uneven.n_control / 4, abs=1)
    assert uneven.n_total > plan.n_total  # an uneven split always costs more users
    mean_plan = power.plan_experiment(20.0, 0.02, sd=60.0)
    assert mean_plan.kind == "mean" and mean_plan.days is None


@pytest.mark.parametrize(
    "call",
    [
        lambda: power.plan_experiment(0.10, 0.0),
        lambda: power.plan_experiment(1.5, 0.05),
        lambda: power.plan_experiment(0.9, 0.5),
        lambda: power.plan_experiment(0.1, 0.05, power=1.0),
        lambda: power.plan_experiment(0.1, 0.05, alpha=0.0),
        lambda: power.plan_experiment(0.1, 0.05, ratio=0.0),
        lambda: power.plan_experiment(0.1, 0.05, daily_users=0),
        lambda: power.plan_experiment(-5.0, 0.05, sd=1.0),
        lambda: power.sample_size_proportions(0.1, 0.1),
        lambda: power.sample_size_means(0.0, 1.0),
        lambda: power.sample_size_means(1.0, 0.0),
        lambda: power.power_proportions(0.1, 0.2, 0),
        lambda: power.power_means(1.0, 1.0, -5),
        lambda: power.mde_means(-1.0, 10),
    ],
)
def test_power_rejects_meaningless_inputs(call):
    with pytest.raises(stats.StatsError):
        call()
