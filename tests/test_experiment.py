import json

import pytest

from abkit import decision, events, experiment, html, report
from abkit.events import InputError
from abkit.experiment import Config


def run(path, **kw):
    conn, info = events.open_log(path)
    result = experiment.analyze(conn, info, Config(**kw))
    return result, decision.decide(result)


def by_key(result):
    return {m["key"]: m for m in result["metrics"]}


def day(n, hour=12):
    return f"2026-03-{n:02d}T{hour:02d}:00:00Z"


def test_counts_by_hand(write_log):
    rows = []
    # 6 control users, 2 buy; 6 treatment users, 4 buy. Purchases are worth 10 each.
    for i in range(6):
        rows.append((f"c{i}", day(1 + i), "visit", "control", "", ""))
        rows.append((f"t{i}", day(1 + i), "visit", "treatment", "", ""))
    for i in (0, 1):
        rows.append((f"c{i}", day(8), "purchase", "control", "10", ""))
    for i in (0, 1, 2, 3):
        rows.append((f"t{i}", day(8), "purchase", "treatment", "10", ""))
    rows.append(("t0", day(9), "purchase", "treatment", "10", ""))  # a repeat purchase
    rows.append(("ghost", day(3), "purchase", "", "99", ""))  # never assigned: ignored
    result, _ = run(write_log(rows), conversions=["purchase"], revenues=["purchase"], bootstrap=0)
    m = by_key(result)
    conv, rev = m["conversion:purchase"]["result"], m["revenue:purchase"]["result"]
    assert (conv["n_a"], conv["n_b"]) == (6, 6)
    assert conv["mean_a"] == pytest.approx(2 / 6) and conv["mean_b"] == pytest.approx(4 / 6)
    assert rev["mean_a"] == pytest.approx(20 / 6) and rev["mean_b"] == pytest.approx(50 / 6)
    assert result["input"]["control"] == "control" and result["srm"]["status"] == "ok"
    assert any("Very small sample" in w for w in result["warnings"])


def test_events_before_exposure_do_not_count(write_log):
    rows = [(f"c{i}", day(5), "visit", "control", "", "") for i in range(3)]
    rows += [(f"t{i}", day(5), "visit", "treatment", "", "") for i in range(3)]
    rows.append(("t0", day(2), "purchase", "", "5", ""))  # before the user entered the test
    rows.append(("t1", day(6), "purchase", "", "5", ""))  # after, even without a variant label
    rows.append(("c0", day(7), "visit", "control", "", ""))  # the experiment runs to day 7
    result, _ = run(write_log(rows), conversions=["purchase"])
    conv = result["metrics"][0]["result"]
    assert conv["mean_b"] == pytest.approx(1 / 3) and conv["mean_a"] == 0


def test_true_lift_is_found_and_shipped(sim_log):
    result, verdict = run(
        sim_log,
        conversions=["purchase"],
        revenues=["purchase"],
        counts=["page_view"],
        ratios=[("click", "page_view")],
        guardrail_events=[("add_to_cart", "down")],
        mde=0.30,
        segments=True,
        bootstrap=300,
    )
    primary = result["metrics"][0]
    assert primary["role"] == "primary" and primary["final"]["lift"] > 0.1
    assert primary["final"]["lift_ci_low"] < 0.30 < primary["final"]["lift_ci_high"] + 0.1
    assert verdict["verdict"] == decision.SHIP and verdict["headline"] == "Ship"
    assert result["plan"]["reached"] is True
    assert result["sequential"]["p_always_valid"] <= 1
    assert len(result["daily"]) in (14, 15)
    assert [m["role"] for m in result["metrics"]] == ["primary"] + ["secondary"] * 3 + ["guardrail"]
    assert all("p_adjusted" in m for m in result["metrics"][1:])
    assert {r["segment"] for r in result["segments"]["rows"]} == {"mobile", "desktop"}
    assert result["metrics"][1]["bootstrap"]["method"].startswith("percentile bootstrap (300")
    # The result is plain JSON: no NaN, no infinity, no custom objects.
    json.dumps(result, allow_nan=False)
    json.dumps(verdict, allow_nan=False)


def test_aa_test_does_not_ship(aa_log):
    result, verdict = run(aa_log, conversions=["purchase"], mde=0.05)
    assert verdict["verdict"] == decision.KEEP_RUNNING
    assert "more day(s) at current traffic" in verdict["headline"]
    assert verdict["more_days"] == result["plan"]["more_days"] > 0
    assert result["plan"]["progress"] < 1
    assert any("users per group it needs" in r for r in verdict["reasons"])


def test_reached_but_no_effect_is_do_not_ship(aa_log):
    result, verdict = run(aa_log, conversions=["purchase"], mde=0.9)
    assert result["plan"]["reached"] is True
    assert verdict["verdict"] == decision.DO_NOT_SHIP
    assert any("No reliable difference" in r for r in verdict["reasons"])


def test_srm_makes_the_result_invalid(tmp_path):
    from abkit import simulate

    path = tmp_path / "srm.csv"
    simulate.write_csv(
        simulate.SimConfig(users=8000, lift=0.3, lose_treatment=0.15, seed=2), str(path)
    )
    result, verdict = run(str(path), conversions=["purchase"], mde=0.3)
    assert result["srm"]["status"] == "fail"
    assert verdict["verdict"] == decision.INVALID
    assert "Sample ratio mismatch" in verdict["reasons"][0]
    assert decision.gate_failures(result, verdict, ["srm", "no-ship", "novelty"]) == [
        "srm",
        "no-ship",
    ]
    # The same data analysed with the split it really had passes the check.
    ok, _ = run(str(path), conversions=["purchase"], split=(1.0, 0.85))
    assert ok["srm"]["status"] in ("ok", "watch")


def test_guardrail_harm_blocks_shipping(write_log):
    rows = []
    for i in range(400):
        for v in ("control", "treatment"):
            uid = f"{v[0]}{i}"
            rows.append((uid, day(1 + i % 14), "visit", v, "", ""))
            buys = i % 10 < (2 if v == "control" else 5)
            cancels = i % 10 < (1 if v == "control" else 4)
            if buys:
                rows.append((uid, day(1 + i % 14, 13), "purchase", v, "", ""))
            if cancels:
                rows.append((uid, day(1 + i % 14, 14), "cancel", v, "", ""))
    result, verdict = run(
        write_log(rows), conversions=["purchase"], guardrail_events=[("cancel", "up")], mde=0.5
    )
    assert result["metrics"][0]["final"]["p_value"] < 0.001  # the primary metric "won"
    assert verdict["verdict"] == decision.DO_NOT_SHIP
    assert "guardrail" in verdict["reasons"][0].lower()
    assert "guardrail" in decision.gate_failures(result, verdict, ["guardrail"])
    # If more cancellations were good (direction "down" is the bad one), it ships.
    _, other = run(
        write_log(rows), conversions=["purchase"], guardrail_events=[("cancel", "down")], mde=0.5
    )
    assert other["verdict"] == decision.SHIP


def test_users_in_both_groups_are_set_aside(write_log):
    rows = [(f"c{i}", day(2), "visit", "control", "", "") for i in range(5)]
    rows += [(f"t{i}", day(2), "visit", "treatment", "", "") for i in range(5)]
    rows += [
        ("both", day(2), "visit", "control", "", ""),
        ("both", day(3), "visit", "treatment", "", ""),
    ]
    result, _ = run(write_log(rows), conversions=["visit"])
    assert result["input"]["users_in_both"] == 1
    assert result["input"]["users_control"] == 5 and result["input"]["users_treatment"] == 5
    assert any("appear in both groups" in w for w in result["warnings"])


def test_group_selection(write_log):
    rows = []
    for v in ("blue", "green", "red"):
        rows += [(f"{v}{i}", day(2), "visit", v, "", "") for i in range(4)]
    path = write_log(rows)
    with pytest.raises(InputError, match="found 3 groups"):
        run(path, conversions=["visit"])
    with pytest.raises(InputError, match="'pink' is not in the data"):
        run(path, conversions=["visit"], control="pink", treatment="red")
    with pytest.raises(InputError, match="must be different"):
        run(path, conversions=["visit"], control="red", treatment="red")
    result, _ = run(path, conversions=["visit"], control="green", treatment="red")
    assert result["input"]["control"] == "green"
    assert any("blue" in w for w in result["warnings"])
    two = write_log([r for r in rows if r[3] != "red"], "two.csv")
    result, _ = run(two, conversions=["visit"], treatment="blue")
    assert result["input"]["control"] == "green"


def test_input_errors(write_log):
    no_variant = write_log(
        [("u1", day(1), "visit", "", "", ""), ("u2", day(1), "visit", "", "", "")]
    )
    with pytest.raises(InputError, match="no rows have a variant"):
        run(no_variant, conversions=["visit"])
    one = write_log(
        [("u1", day(1), "visit", "a", "", ""), ("u2", day(1), "visit", "a", "", "")], "one.csv"
    )
    with pytest.raises(InputError, match="need two experiment groups"):
        run(one, conversions=["visit"])
    tiny = write_log(
        [("u1", day(1), "visit", "a", "", ""), ("u2", day(1), "visit", "b", "", "")], "tiny.csv"
    )
    with pytest.raises(InputError, match="too few users"):
        run(tiny, conversions=["visit"])
    ok = write_log([(f"u{i}", day(1), "visit", "ab"[i % 2], "", "") for i in range(8)], "ok.csv")
    with pytest.raises(InputError, match="at least one metric"):
        run(ok)
    with pytest.raises(InputError, match="--start must be before --end"):
        run(ok, conversions=["visit"], start=2000000000, end=1000000000)
    result, verdict = run(ok, conversions=["never_happens"])
    assert any("No 'never_happens' events" in w for w in result["warnings"])
    assert verdict["verdict"] == decision.KEEP_RUNNING


def test_cuped_and_winsorising_on_simulated_log(sim_log):
    result, verdict = run(
        sim_log,
        counts=["page_view"],
        revenues=["purchase"],
        cuped=True,
        winsorize=95.0,
        bootstrap=0,
    )
    views = by_key(result)["count:page_view"]
    assert views["cuped"]["variance_reduction"] > 0.15
    assert views["cuped"]["covariate"] == "pre-period count of the same event"
    assert views["final"]["method"] == "Welch's t-test on CUPED"
    plain = views["result"]["ci_high"] - views["result"]["ci_low"]
    assert views["final"]["ci_high"] - views["final"]["ci_low"] < plain
    rev = by_key(result)["revenue:purchase"]
    assert rev["winsor"]["percentile"] == 95.0
    assert rev["winsor"]["capped_control"] + rev["winsor"]["capped_treatment"] > 0
    assert rev["result"]["mean_a"] < rev["winsor"]["raw"]["mean_a"]
    assert any("CUPED used" in c for c in verdict["caveats"])


def test_cuped_without_pre_period_warns(aa_log, write_log):
    rows = [(f"u{i}", day(1 + i % 5), "visit", "ab"[i % 2], "", "") for i in range(40)]
    rows += [(f"u{i}", day(6), "buy", "ab"[i % 2], "3", "") for i in range(0, 40, 3)]
    result, _ = run(write_log(rows), conversions=["buy"], cuped=True)
    assert result["metrics"][0]["cuped"] is None
    assert any("no usable pre-period" in w for w in result["metrics"][0]["warnings"])


def test_novelty_is_flagged(tmp_path):
    from abkit import simulate

    path = tmp_path / "novelty.csv"
    simulate.write_csv(
        simulate.SimConfig(users=60000, days=14, pre_days=0, lift=0.0, novelty=2.0, seed=4),
        str(path),
    )
    result, verdict = run(str(path), conversions=["purchase"], mde=0.2)
    assert result["novelty"]["first_half_lift"] > result["novelty"]["second_half_lift"]
    assert result["novelty"]["status"] == "novelty"
    assert any("novelty effect" in c for c in verdict["caveats"])
    assert decision.gate_failures(result, verdict, ["novelty"]) == ["novelty"]


def test_simpson_warning_from_segments(write_log):
    # Treatment wins inside both segments but its users are mostly in the
    # low-converting segment, so it loses overall.
    rows = []

    def add(prefix, variant, segment, n, converters):
        for i in range(n):
            uid = f"{prefix}{i}"
            rows.append((uid, day(1 + i % 7), "visit", variant, "", segment))
            if i < converters:
                rows.append((uid, day(8), "buy", variant, "", segment))

    add("ce", "control", "easy", 900, 720)  # 80%
    add("ch", "control", "hard", 100, 20)  # 20%
    add("te", "treatment", "easy", 100, 85)  # 85%
    add("th", "treatment", "hard", 900, 225)  # 25%
    result, verdict = run(write_log(rows), conversions=["buy"], segments=True, mde=0.5)
    s = result["segments"]["simpson"]
    assert s["reversal"] and s["pooled_diff"] < 0 < s["stratified_diff"]
    assert any("Simpson's paradox" in c for c in verdict["caveats"])
    assert decision.gate_failures(result, verdict, ["simpson"]) == ["simpson"]
    no_segments, _ = run(
        write_log([r[:5] + ("",) for r in rows], "plain.csv"), conversions=["buy"], segments=True
    )
    assert no_segments["segments"] is None


def test_no_time_mode(write_log):
    rows = [(f"u{i}", "2020-01-01", "install", "ab"[i % 2], "", "") for i in range(400)]
    rows += [(f"u{i}", "2020-01-01", "kept", "ab"[i % 2], "", "") for i in range(0, 400, 5)]
    result, verdict = run(write_log(rows), conversions=["kept"], no_time=True)
    assert (
        result["sequential"] is None and result["daily"] == [] and result["input"]["days"] is None
    )
    assert verdict["verdict"] == decision.KEEP_RUNNING
    assert "more users per group" in verdict["headline"]
    assert "no usable timestamps" in report.experiment_text(result, verdict)


def test_early_stop_uses_the_always_valid_p_value(tmp_path):
    from abkit import simulate

    path = tmp_path / "big.csv"
    simulate.write_csv(simulate.SimConfig(users=20000, lift=0.6, pre_days=0, seed=8), str(path))
    result, verdict = run(str(path), conversions=["purchase"], mde=0.02)
    assert result["plan"]["reached"] is False  # a 2% effect would need far more users
    assert result["sequential"]["p_always_valid"] < 0.05
    assert verdict["verdict"] == decision.SHIP
    assert any("always-valid p-value" in r for r in verdict["reasons"])
    assert (
        result["sequential"]["first_significant_day"]
        >= result["sequential"]["naive_first_significant_day"]
    )


def test_reports_render_everything(sim_log):
    result, verdict = run(
        sim_log,
        conversions=["purchase"],
        revenues=["purchase"],
        segments=True,
        cuped=True,
        bootstrap=200,
        mde=0.3,
    )
    text = report.experiment_text(result, verdict)
    md = report.experiment_markdown(result, verdict)
    page = html.experiment_html(result, verdict)
    for out in (text, md, page):
        assert "Ship" in out and "Sample ratio (SRM)" in out and "purchase" in out
    assert "DECISION: Ship" in text and "**Decision: Ship**" in md
    assert "| Metric | Role |" in md
    assert page.count("<svg") == 3 and "Always-valid p" in page
