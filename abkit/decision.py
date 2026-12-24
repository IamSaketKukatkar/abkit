"""Turn the analysis into a recommendation a product team can act on.

The rules, in the order they are applied:

1. **Broken split (SRM)** -> "Do not trust this result". Nothing else matters
   until the split is fixed.
2. **A guardrail metric got reliably worse** -> "Do not ship".
3. **The planned sample size has been reached** -> read the ordinary test
   once: reliably better -> "Ship"; reliably worse or no reliable difference
   -> "Do not ship".
4. **The planned sample size has not been reached** -> the ordinary p-value
   is not safe to act on (that would be peeking). Use the always-valid
   p-value instead: if it is already below alpha, stopping early is allowed;
   otherwise -> "Keep running: N more days at current traffic".

Everything that does not change the verdict but should change how much you
trust it (novelty, Simpson's paradox, small samples, capped outliers, ...)
is listed as a caveat.
"""

from __future__ import annotations

SHIP = "ship"
DO_NOT_SHIP = "do_not_ship"
KEEP_RUNNING = "keep_running"
INVALID = "invalid"


def pct(x: float | None, digits: int = 1, signed: bool = False) -> str:
    if x is None:
        return "n/a"
    return f"{x * 100:+.{digits}f}%" if signed else f"{x * 100:.{digits}f}%"


def num(x: float | None, digits: int = 4) -> str:
    if x is None:
        return "n/a"
    if x == 0:
        return "0"
    if abs(x) >= 1000:
        return f"{x:,.0f}"
    if abs(x) < 10 ** (-digits):
        return f"{x:.1e}"
    return f"{x:.{digits}g}"


def pval(p: float | None) -> str:
    if p is None:
        return "n/a"
    if p < 0.0001:
        return f"{p:.1e}"
    return f"{p:.4f}"


def metric_value(kind: str, x: float | None) -> str:
    if x is None:
        return "n/a"
    return pct(x, 2) if kind == "conversion" else num(x)


def describe(metric: dict) -> str:
    """One sentence: what happened to this metric."""
    f = metric["final"]
    kind = metric["kind"]
    text = (
        f"{metric['label']}: {metric_value(kind, f['mean_a'])} in control, "
        f"{metric_value(kind, f['mean_b'])} in treatment"
    )
    if f["lift"] is not None:
        text += (
            f" ({pct(f['lift'], 1, True)} relative, 95% interval "
            f"{pct(f['lift_ci_low'], 1, True)} to {pct(f['lift_ci_high'], 1, True)}"
        )
        text += f", p = {pval(f['p_value'])})"
    else:
        text += f" (p = {pval(f['p_value'])})"
    return text + "."


def _harmed(metric: dict, alpha: float) -> bool:
    if metric["role"] != "guardrail":
        return False
    p = metric.get("p_adjusted", {}).get("benjamini_hochberg", metric["final"]["p_value"])
    diff = metric["final"]["diff"]
    worse = diff < 0 if metric["bad_direction"] == "down" else diff > 0
    return p is not None and p < alpha and worse


def decide(result: dict) -> dict:
    alpha = result["settings"]["alpha"]
    primary = result["metrics"][0]
    final = primary["final"]
    plan = result["plan"]
    seq = result["sequential"]
    srm = result["srm"]
    inp = result["input"]
    reasons: list[str] = []
    caveats: list[str] = []
    more_days = None

    split_text = (
        f"{srm['observed'][0]:,} users in {inp['control']} and {srm['observed'][1]:,} in "
        f"{inp['treatment']} (planned {pct(srm['ratios'][0], 1)} / {pct(srm['ratios'][1], 1)}, "
        f"chi-square p = {pval(srm['p_value'])})"
    )
    harmed = [m for m in result["metrics"] if _harmed(m, alpha)]
    p = final["p_value"]
    better = final["diff"] > 0
    significant = p is not None and p < alpha
    progress = plan.get("progress")

    if srm["status"] == "fail":
        verdict = INVALID
        headline = "Do not trust this result: fix the experiment first"
        reasons.append(
            f"Sample ratio mismatch: {split_text}. A gap this large almost never happens by "
            "chance, so something other than the random split decided who is in which group."
        )
        reasons.append(
            "Whatever removed or added those users probably also changed the metrics, so the "
            "comparison below cannot be trusted in either direction."
        )
    elif harmed:
        verdict = DO_NOT_SHIP
        headline = "Do not ship"
        for m in harmed:
            reasons.append("A guardrail metric got reliably worse. " + describe(m))
        reasons.append("Primary metric, for reference. " + describe(primary))
    elif plan.get("reached"):
        reasons.append(describe(primary))
        reasons.append(
            f"The experiment reached its planned size ({plan['required_control']:,} users in "
            f"control for a {pct(abs(plan['mde_relative']), 1)} minimum detectable effect), so "
            "the ordinary test can be read once, now."
        )
        if significant and better:
            verdict, headline = SHIP, "Ship"
            reasons.append(
                f"The improvement is statistically reliable (p = {pval(p)}, below {alpha:g})."
            )
        elif significant:
            verdict, headline = DO_NOT_SHIP, "Do not ship"
            reasons.append(f"The treatment is reliably worse (p = {pval(p)}, below {alpha:g}).")
        else:
            verdict, headline = DO_NOT_SHIP, "Do not ship"
            reasons.append(
                f"No reliable difference was found (p = {pval(p)}, not below {alpha:g}). The "
                "experiment was large enough to detect the effect it was planned for, so any "
                "real effect is probably smaller than that."
            )
    else:
        early = seq is not None and seq["p_always_valid"] < alpha
        size_text = ""
        if plan.get("required_control"):
            size_text = (
                f"The experiment has {plan['n_control']:,} of the {plan['required_control']:,} "
                f"users per group it needs ({pct(progress, 0)}) to detect a "
                f"{pct(abs(plan['mde_relative']), 1)} relative change with "
                f"{pct(plan['power'], 0)} power."
            )
        if early:
            verdict, headline = (SHIP, "Ship") if better else (DO_NOT_SHIP, "Do not ship")
            reasons.append(describe(primary))
            reasons.append(
                f"{size_text} Stopping early is still safe here: the always-valid p-value, "
                f"which stays honest however often you look, is {pval(seq['p_always_valid'])} "
                f"(below {alpha:g})."
            )
            if not better:
                reasons.append("The treatment is reliably worse than control.")
        else:
            verdict = KEEP_RUNNING
            more_days = plan.get("more_days")
            if more_days:
                headline = f"Keep running: {more_days} more day(s) at current traffic"
            elif plan.get("more_users_per_group"):
                headline = (
                    f"Keep running: about {plan['more_users_per_group']:,} more users "
                    "per group are needed"
                )
            else:
                headline = "Keep running: the experiment is too small to decide"
            reasons.append(size_text or "The experiment has not reached a decision yet.")
            reasons.append(describe(primary))
            if significant:
                reasons.append(
                    f"The ordinary p-value ({pval(p)}) is already below {alpha:g}, but acting on "
                    "it now would be peeking: checking every day and stopping at the first "
                    "'significant' result produces many false wins. The always-valid p-value, "
                    f"which allows for peeking, is {pval(seq['p_always_valid']) if seq else 'n/a'}."
                )
            elif seq is not None:
                reasons.append(
                    f"Neither the ordinary p-value ({pval(p)}) nor the peeking-safe one "
                    f"({pval(seq['p_always_valid'])}) is below {alpha:g} yet."
                )

    # ---- caveats ----------------------------------------------------------
    if srm["status"] == "watch":
        caveats.append(
            f"The split is slightly off: {split_text}. That is below the usual alarm level "
            f"but worth a look at how users were assigned and logged."
        )
    if verdict == SHIP and final["lift_ci_low"] is not None:
        if final["lift_ci_low"] < abs(plan["mde_relative"]):
            caveats.append(
                f"The true lift could be as small as {pct(final['lift_ci_low'], 1, True)} "
                "(the low end of the interval), so plan for less than the headline number."
            )
    nov = result.get("novelty")
    if nov and nov["status"] == "novelty":
        caveats.append(
            f"Possible novelty effect: the daily lift is shrinking (average "
            f"{pct(nov['first_half_lift'], 1, True)} in the first half, "
            f"{pct(nov['second_half_lift'], 1, True)} in the second; trend p = "
            f"{pval(nov['p_value'])}). The long-run effect may be smaller than measured."
        )
    elif nov and nov["status"] == "primacy":
        caveats.append(
            f"Possible primacy effect: the daily lift is growing (average "
            f"{pct(nov['first_half_lift'], 1, True)} in the first half, "
            f"{pct(nov['second_half_lift'], 1, True)} in the second; trend p = "
            f"{pval(nov['p_value'])}). Users may still be getting used to the change."
        )
    seg = result.get("segments")
    if seg and seg.get("simpson"):
        s = seg["simpson"]
        if s["reversal"] or s["mix_shift"]:
            caveats.append(
                "Simpson's paradox warning: the overall difference "
                f"({num(s['pooled_diff'])}) points the opposite way to the difference inside "
                f"segments ({num(s['stratified_diff'])} after re-weighting). The two groups "
                "contain different mixes of segments, so read the per-segment numbers."
            )
        wins = [
            r["segment"] for r in seg["rows"] if "result" in r and r["result"]["p_value"] < alpha
        ]
        kept = [
            r["segment"]
            for r in seg["rows"]
            if "p_adjusted" in r and r["p_adjusted"]["benjamini_hochberg"] < alpha
        ]
        if len(wins) > len(kept):
            caveats.append(
                f"{len(wins)} segment(s) look significant on their own but only {len(kept)} "
                "remain after correcting for the number of segments checked. Treat segment "
                "findings as ideas to test, not results."
            )
    side = [m for m in result["metrics"] if m["role"] == "secondary"]
    lost = [
        m["label"]
        for m in side
        if m["final"]["p_value"] < alpha and m["p_adjusted"]["benjamini_hochberg"] >= alpha
    ]
    if lost:
        caveats.append(
            "These secondary metrics look significant alone but not after correcting for "
            f"checking several metrics (Benjamini-Hochberg): {', '.join(lost)}."
        )
    if primary.get("winsor"):
        w = primary["winsor"]
        caveats.append(
            f"Values above the {w['percentile']:g}th percentile ({num(w['cap'])}) were capped: "
            f"{w['capped_control']} users in control and {w['capped_treatment']} in treatment. "
            f"Uncapped, the lift is {pct(w['raw']['lift'], 1, True)} (p = {pval(w['raw']['p_value'])})."
        )
    if primary.get("cuped"):
        c = primary["cuped"]
        caveats.append(
            f"CUPED used the {c['covariate']} and removed "
            f"{pct(c['variance_reduction'], 1)} of the variance. Without it the result is "
            f"{pct(c['unadjusted']['lift'], 1, True)} (p = {pval(c['unadjusted']['p_value'])})."
        )
    for m in result["metrics"]:
        caveats += [f"{m['label']}: {w}" for w in m["warnings"]]
    caveats += result["warnings"]
    return {
        "verdict": verdict,
        "headline": headline,
        "reasons": [r for r in reasons if r],
        "caveats": caveats,
        "more_days": more_days,
    }


def gate_failures(result: dict, decision: dict, fail_on: list[str]) -> list[str]:
    """Which of the requested --fail-on conditions are true."""
    alpha = result["settings"]["alpha"]
    nov = result.get("novelty") or {}
    seg = (result.get("segments") or {}).get("simpson") or {}
    checks = {
        "srm": result["srm"]["status"] == "fail",
        "guardrail": any(_harmed(m, alpha) for m in result["metrics"]),
        "novelty": nov.get("status") in ("novelty", "primacy"),
        "simpson": bool(seg.get("reversal") or seg.get("mix_shift")),
        "underpowered": not result["plan"].get("reached"),
        "no-ship": decision["verdict"] != SHIP,
    }
    return [name for name in fail_on if checks.get(name)]


FAIL_ON_CHOICES = ("srm", "guardrail", "novelty", "simpson", "underpowered", "no-ship")
