"""Simulation studies: does abkit behave the way the theory says it should?

Every study generates seeded synthetic data where the truth is known, runs
abkit's own functions on it thousands of times, and counts what happened.
Nothing here is real user data.

    python scripts/simulation_study.py            # full run (a few minutes)
    python scripts/simulation_study.py --quick    # 10x fewer repetitions

Writes docs/SIMULATIONS.md and docs/simulations.json.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import random
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from abkit import guardrails, power, sequential, stats  # noqa: E402

ALPHA = 0.05


def binom(rng: random.Random, n: int, p: float) -> int:
    """Binomial draw. Python 3.12+ has a fast exact one built in; older
    versions fall back to abkit's own exact (slower) method."""
    if hasattr(rng, "binomialvariate"):
        return rng.binomialvariate(n, p)
    return stats.binomial_draw(rng, n, p)


def se(rate: float, n: int) -> float:
    """Standard error of a measured proportion (how much it would wobble
    between runs of this script with different seeds)."""
    return math.sqrt(max(rate * (1 - rate), 0.0) / n)


def study_peeking(sims: int, seed: int) -> list[dict]:
    """A/A tests (no real difference) checked once a day."""
    out = []
    base, per_day, mde = 0.10, 1000, 0.05
    for days in (7, 14, 28):
        rng = random.Random(seed + days)
        fixed = naive = seq_fixed_tau = seq_as_used = 0
        for _ in range(sims):
            ca = cb = n = 0
            looks = []
            hit_naive = hit_used = False
            for _day in range(days):
                n += per_day
                ca += binom(rng, per_day, base)
                cb += binom(rng, per_day, base)
                p = stats.two_proportion_ztest(ca, n, cb, n).p_value
                hit_naive = hit_naive or p < ALPHA
                looks.append(sequential.bernoulli_look(ca, n, cb, n))
                if not hit_used:
                    # "As used": tau is rebuilt from today's control rate, as
                    # `abkit analyze` does when no --baseline is given.
                    tau = mde * (ca / n)
                    if tau > 0:
                        path = sequential.msprt_path(looks, tau, ALPHA)
                        hit_used = path[-1].p_always_valid < ALPHA
            fixed += p < ALPHA
            naive += hit_naive
            seq_as_used += hit_used
            path = sequential.msprt_path(looks, mde * base, ALPHA)
            seq_fixed_tau += path[-1].p_always_valid < ALPHA
        out.append(
            {
                "days": days,
                "looks": days,
                "sims": sims,
                "users_per_group": days * per_day,
                "fixed_horizon_fpr": fixed / sims,
                "naive_peeking_fpr": naive / sims,
                "msprt_fpr_fixed_tau": seq_fixed_tau / sims,
                "msprt_fpr_as_used": seq_as_used / sims,
            }
        )
    return out


def study_power(sims: int, seed: int) -> list[dict]:
    """Experiments with a real effect, sized by the calculator."""
    out = []
    for i, (base, lift, target) in enumerate(
        [(0.10, 0.05, 0.80), (0.10, 0.10, 0.90), (0.03, 0.10, 0.80), (0.30, 0.03, 0.50)]
    ):
        rng = random.Random(seed + i)
        p_b = base * (1 + lift)
        n = math.ceil(power.sample_size_proportions(base, p_b, target))
        predicted = power.power_proportions(base, p_b, n)
        days = 14
        per_day = math.ceil(n / days)
        wins = seq_wins = 0
        stop_days = []
        for _ in range(sims):
            ca = cb = m = 0
            looks = []
            for _day in range(days):
                m += per_day
                ca += binom(rng, per_day, base)
                cb += binom(rng, per_day, p_b)
                looks.append(sequential.bernoulli_look(ca, m, cb, m))
            res = stats.two_proportion_ztest(ca, m, cb, m)
            wins += res.p_value < ALPHA
            path = sequential.msprt_path(looks, lift * base, ALPHA)
            crossed = next((s.index + 1 for s in path if s.p_always_valid < ALPHA), None)
            if crossed is not None:
                seq_wins += 1
                stop_days.append(crossed)
        out.append(
            {
                "baseline": base,
                "relative_lift": lift,
                "target_power": target,
                "users_per_group": per_day * days,
                "calculator_power": power.power_proportions(base, p_b, per_day * days),
                "calculator_power_at_exact_n": predicted,
                "measured_power": wins / sims,
                "msprt_power_14_daily_looks": seq_wins / sims,
                "msprt_mean_stop_day": sum(stop_days) / len(stop_days) if stop_days else None,
                "sims": sims,
            }
        )
    return out


def study_cuped(sims: int, seed: int) -> list[dict]:
    """A metric that depends on pre-period behaviour, A/A and A/B."""
    out = []
    n = 1000
    for i, rho in enumerate((0.3, 0.5, 0.7, 0.9)):
        rng = random.Random(seed + i)
        # y = slope * x + noise, with the noise sized so corr(x, y) = rho.
        noise_sd = math.sqrt(1 / rho**2 - 1)
        reductions, plain_diffs, cuped_diffs = [], [], []
        fp_plain = fp_cuped = hit_plain = hit_cuped = 0
        effect = 0.1
        for _ in range(sims):
            xa = [rng.gauss(0, 1) for _ in range(n)]
            xb = [rng.gauss(0, 1) for _ in range(n)]
            ya = [x + rng.gauss(0, noise_sd) for x in xa]
            yb = [x + rng.gauss(0, noise_sd) for x in xb]
            res = guardrails.cuped(ya, xa, yb, xb)
            reductions.append(res.variance_reduction)
            plain_diffs.append(res.unadjusted.diff)
            cuped_diffs.append(res.comparison.diff)
            fp_plain += res.unadjusted.p_value < ALPHA
            fp_cuped += res.comparison.p_value < ALPHA
            # The same data with a true effect added to the treatment group.
            yb2 = [y + effect * math.sqrt(1 + noise_sd**2) for y in yb]
            res2 = guardrails.cuped(ya, xa, yb2, xb)
            hit_plain += res2.unadjusted.p_value < ALPHA
            hit_cuped += res2.comparison.p_value < ALPHA
        out.append(
            {
                "correlation": rho,
                "theory_reduction": rho**2,
                "mean_measured_reduction": stats.mean(reductions),
                "estimator_variance_reduction": 1
                - stats.variance(cuped_diffs) / stats.variance(plain_diffs),
                "aa_fpr_plain": fp_plain / sims,
                "aa_fpr_cuped": fp_cuped / sims,
                "power_plain": hit_plain / sims,
                "power_cuped": hit_cuped / sims,
                "users_per_group": n,
                "sims": sims,
            }
        )
    return out


def study_ratio(sims: int, seed: int) -> dict:
    """Click-through rate A/A test: page views are not independent."""
    rng = random.Random(seed)
    n = 1500
    naive = delta = 0

    def group():
        clicks, views = [], []
        for _ in range(n):
            v = 1 + int(rng.expovariate(1 / 4.0))
            rate = rng.betavariate(2, 8)
            clicks.append(float(binom(rng, v, rate)))
            views.append(float(v))
        return clicks, views

    for _ in range(sims):
        ca, va = group()
        cb, vb = group()
        # Wrong: treat every page view as an independent coin flip.
        wrong = stats.two_proportion_ztest(int(sum(ca)), int(sum(va)), int(sum(cb)), int(sum(vb)))
        naive += wrong.p_value < ALPHA
        delta += stats.delta_ratio_test(ca, va, cb, vb).p_value < ALPHA
    return {
        "users_per_group": n,
        "sims": sims,
        "naive_fpr": naive / sims,
        "delta_fpr": delta / sims,
    }


def study_multiple(sims: int, seed: int) -> dict:
    """Twenty metrics, none of which really moved."""
    rng = random.Random(seed)
    m, n, base = 20, 2000, 0.10
    raw = bonf = bh = 0
    for _ in range(sims):
        ps = [
            stats.two_proportion_ztest(binom(rng, n, base), n, binom(rng, n, base), n).p_value
            for _ in range(m)
        ]
        raw += min(ps) < ALPHA
        bonf += min(guardrails.bonferroni(ps)) < ALPHA
        bh += min(guardrails.benjamini_hochberg(ps)) < ALPHA
    return {
        "metrics": m,
        "sims": sims,
        "any_false_win_uncorrected": raw / sims,
        "any_false_win_bonferroni": bonf / sims,
        "any_false_win_benjamini_hochberg": bh / sims,
        "theory_uncorrected": 1 - (1 - ALPHA) ** m,
    }


def study_skewed(sims: int, seed: int) -> dict:
    """Revenue per user: 10% of users buy, order values have a long tail."""
    rng = random.Random(seed)
    n = 2000

    def group():
        return [rng.lognormvariate(3.2, 1.0) if rng.random() < 0.1 else 0.0 for _ in range(n)]

    welch = boot_miss = boot_n = 0
    for i in range(sims):
        a, b = group(), group()
        welch += stats.welch_ttest(a, b).p_value < ALPHA
        if i < sims // 4:  # the bootstrap is slow, so it gets a quarter of the runs
            res = stats.bootstrap_diff(a, b, 500, seed=i)
            boot_n += 1
            boot_miss += not (res.ci_low <= 0.0 <= res.ci_high)
    return {
        "users_per_group": n,
        "sims": sims,
        "welch_fpr": welch / sims,
        "bootstrap_sims": boot_n,
        "bootstrap_interval_misses_zero": boot_miss / boot_n,
    }


def study_srm(sims: int, seed: int) -> dict | None:
    """The SRM alarm: how often it fires on a fair split, and how often it
    catches a split where 1% of treatment users are silently lost."""
    rng = random.Random(seed)
    if not hasattr(rng, "binomialvariate"):
        return None  # needs the fast binomial sampler from Python 3.12+
    total = 1_000_000
    false_alarm = false_alarm_05 = caught = 0
    for _ in range(sims):
        b = rng.binomialvariate(total, 0.5)
        res = guardrails.srm_check([total - b, b])
        false_alarm += res.status == "fail"
        false_alarm_05 += res.p_value < 0.05
        lost = rng.binomialvariate(b, 0.01)
        caught += guardrails.srm_check([total - b, b - lost]).status == "fail"
    return {
        "users": total,
        "sims": sims,
        "threshold": guardrails.SRM_THRESHOLD,
        "false_alarm_rate": false_alarm / sims,
        "false_alarm_rate_if_threshold_were_0.05": false_alarm_05 / sims,
        "detection_rate_1pct_loss": caught / sims,
    }


def pc(x: float | None, d: int = 1) -> str:
    return "n/a" if x is None else f"{100 * x:.{d}f}%"


def render(r: dict) -> str:
    m = r["meta"]
    L = [
        "# Simulation studies",
        "",
        f"Recorded {m['date']} on {m['machine']} (Python {m['python']}); "
        f"the whole script took {m['seconds']:.0f} s. Seed {m['seed']}. "
        "Reproduce with `python scripts/simulation_study.py`.",
        "",
        "All data here is synthetic and generated from a fixed seed, with the truth known in "
        "advance. Each number is a count of what abkit's own functions did. A measured rate "
        "from N runs has a standard error of about sqrt(rate x (1 - rate) / N); it is shown "
        "as `+/-`.",
        "",
        "## 1. False positives: fixed horizon, peeking, and the sequential test",
        "",
        "A/A tests: both groups have a true conversion rate of 10%, 1,000 new users per group "
        "per day, alpha = 0.05. A correct method should call a difference about 5% of the time.",
        "",
        "| Days (daily looks) | Runs | Look once at the end | Stop at first p < 0.05 (peeking) | mSPRT, fixed tau | mSPRT, as used by `analyze` |",
        "|---|---|---|---|---|---|",
    ]
    for p in r["peeking"]:
        n = p["sims"]
        L.append(
            f"| {p['days']} | {n:,} | {pc(p['fixed_horizon_fpr'], 2)} +/- {pc(se(p['fixed_horizon_fpr'], n), 2)} "
            f"| **{pc(p['naive_peeking_fpr'], 1)}** +/- {pc(se(p['naive_peeking_fpr'], n), 1)} "
            f"| {pc(p['msprt_fpr_fixed_tau'], 2)} | {pc(p['msprt_fpr_as_used'], 2)} |"
        )
    L += [
        "",
        "Reading it: looking once gives the promised 5%. Checking daily and stopping at the "
        "first 'significant' day multiplies the false-positive rate several times, and it gets "
        "worse the longer you keep looking. The always-valid p-value stays under 5% for any "
        "number of looks; it is conservative (well under 5%), which is the price of being "
        "allowed to stop at any time.",
        "",
        "## 2. Power: does the sample-size calculator tell the truth?",
        "",
        "Experiments with a real lift, sized by `abkit plan` (rounded up to 14 equal days).",
        "",
        "| Baseline | True lift | Users per group | Calculator says | Measured (look once) | mSPRT with 14 daily looks | mSPRT mean stopping day |",
        "|---|---|---|---|---|---|---|",
    ]
    for p in r["power"]:
        n = p["sims"]
        stop = p["msprt_mean_stop_day"]
        L.append(
            f"| {pc(p['baseline'], 0)} | +{pc(p['relative_lift'], 0)} | {p['users_per_group']:,} "
            f"| {pc(p['calculator_power'], 1)} | {pc(p['measured_power'], 1)} +/- {pc(se(p['measured_power'], n), 1)} "
            f"| {pc(p['msprt_power_14_daily_looks'], 1)} | {'n/a' if stop is None else f'{stop:.1f}'} |"
        )
    L += [
        "",
        f"({r['power'][0]['sims']:,} runs per row.) The measured power matches the calculator. "
        "The sequential test finds fewer of the real effects at the same sample size: that is "
        "the honest cost of early stopping, and why `abkit analyze` uses the ordinary test once "
        "the planned sample is reached and the sequential one only before that.",
        "",
        "## 3. CUPED: measured variance reduction",
        "",
        "1,000 users per group; the metric is correlated with a pre-period value. Theory says "
        "the variance falls by the correlation squared.",
        "",
        "| Correlation | Theory | Mean reported by abkit | Actual drop in the estimate's variance | A/A false positives, plain | A/A false positives, CUPED | Power, plain | Power, CUPED |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for c in r["cuped"]:
        L.append(
            f"| {c['correlation']} | {pc(c['theory_reduction'], 0)} | {pc(c['mean_measured_reduction'], 1)} "
            f"| {pc(c['estimator_variance_reduction'], 1)} | {pc(c['aa_fpr_plain'], 1)} | {pc(c['aa_fpr_cuped'], 1)} "
            f"| {pc(c['power_plain'], 1)} | {pc(c['power_cuped'], 1)} |"
        )
    L += [
        "",
        f"({r['cuped'][0]['sims']:,} runs per row; the true effect in the power columns is 0.1 "
        "standard deviations.) The 'actual drop' column compares the spread of the estimates "
        "across runs, so it does not rely on abkit's own variance formula. CUPED keeps the "
        "false-positive rate at 5% and turns the saved variance into power.",
        "",
        "## 4. Ratio metrics: page views are not users",
        "",
        f"Click-through rate A/A test, {r['ratio']['users_per_group']:,} users per group, each with "
        "several page views and their own click habit.",
        "",
        "| Method | False-positive rate |",
        "|---|---|",
        f"| z-test treating every page view as independent (wrong) | **{pc(r['ratio']['naive_fpr'], 1)}** |",
        f"| Delta method with the user as the unit (abkit) | {pc(r['ratio']['delta_fpr'], 1)} +/- {pc(se(r['ratio']['delta_fpr'], r['ratio']['sims']), 1)} |",
        "",
        f"({r['ratio']['sims']:,} runs.)",
        "",
        "## 5. Many metrics: the chance of at least one false win",
        "",
        f"{r['multiple']['metrics']} conversion metrics, none of which really moved.",
        "",
        "| Correction | Chance at least one metric looks significant |",
        "|---|---|",
        f"| None | **{pc(r['multiple']['any_false_win_uncorrected'], 1)}** (theory {pc(r['multiple']['theory_uncorrected'], 1)}) |",
        f"| Bonferroni | {pc(r['multiple']['any_false_win_bonferroni'], 1)} |",
        f"| Benjamini-Hochberg | {pc(r['multiple']['any_false_win_benjamini_hochberg'], 1)} |",
        "",
        f"({r['multiple']['sims']:,} runs.)",
        "",
        "## 6. Skewed revenue",
        "",
        f"Revenue per user where 10% of users buy and order values have a long tail, "
        f"{r['skewed']['users_per_group']:,} users per group, A/A.",
        "",
        "| Method | Rate | Runs |",
        "|---|---|---|",
        f"| Welch's t-test false positives | {pc(r['skewed']['welch_fpr'], 1)} +/- {pc(se(r['skewed']['welch_fpr'], r['skewed']['sims']), 1)} | {r['skewed']['sims']:,} |",
        f"| Bootstrap 95% interval does not contain zero | {pc(r['skewed']['bootstrap_interval_misses_zero'], 1)} +/- {pc(se(r['skewed']['bootstrap_interval_misses_zero'], r['skewed']['bootstrap_sims']), 1)} | {r['skewed']['bootstrap_sims']:,} |",
        "",
    ]
    if r.get("srm"):
        s = r["srm"]
        L += [
            "## 7. The SRM alarm",
            "",
            f"{s['users']:,} users split 50/50, {s['sims']:,} runs.",
            "",
            "| Situation | Alarm fires |",
            "|---|---|",
            f"| Fair split, threshold p < {s['threshold']:g} (abkit) | {pc(s['false_alarm_rate'], 2)} |",
            f"| Fair split, if the threshold were p < 0.05 | {pc(s['false_alarm_rate_if_threshold_were_0.05'], 1)} |",
            f"| 1% of treatment users silently lost, threshold p < {s['threshold']:g} | {pc(s['detection_rate_1pct_loss'], 1)} |",
            "",
            "The strict threshold almost never cries wolf and still catches a 1% loss at this size.",
            "",
        ]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="10x fewer repetitions")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    k = 10 if args.quick else 1
    t0 = time.perf_counter()
    results = {}
    for name, fn, sims in (
        ("peeking", study_peeking, 10000),
        ("power", study_power, 4000),
        ("cuped", study_cuped, 2000),
        ("ratio", study_ratio, 2000),
        ("multiple", study_multiple, 5000),
        ("skewed", study_skewed, 2000),
        ("srm", study_srm, 20000),
    ):
        t = time.perf_counter()
        results[name] = fn(sims // k, args.seed)
        print(f"{name}: {time.perf_counter() - t:.1f} s", flush=True)
    results["meta"] = {
        "date": date.today().isoformat(),
        "machine": f"{platform.system()} {platform.machine()}",
        "python": platform.python_version(),
        "seconds": time.perf_counter() - t0,
        "seed": args.seed,
        "quick": args.quick,
        "note": "synthetic data, seeded",
    }
    if args.quick:
        print(render(results))
        return
    (ROOT / "docs" / "simulations.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
    (ROOT / "docs" / "SIMULATIONS.md").write_text(render(results) + "\n", encoding="utf-8")
    print("wrote docs/SIMULATIONS.md and docs/simulations.json")


if __name__ == "__main__":
    main()
