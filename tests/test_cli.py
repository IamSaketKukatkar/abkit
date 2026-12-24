import json
import os

import pytest

from abkit import __version__, cli


def run(capsys, *argv):
    code = cli.main(list(argv))
    out = capsys.readouterr()
    return code, out.out, out.err


def test_version_and_help(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["--version"])
    assert exc.value.code == 0 and capsys.readouterr().out.strip() == f"abkit {__version__}"
    with pytest.raises(SystemExit) as exc:
        cli.main([])
    assert exc.value.code == 2


@pytest.mark.parametrize(
    "argv",
    [
        ["analyze", "x.csv", "--conversion", "buy", "--alpha", "0"],
        ["analyze", "x.csv", "--conversion", "buy", "--alpha", "1"],
        ["analyze", "x.csv", "--conversion", "buy", "--alpha", "abc"],
        ["analyze", "x.csv", "--conversion", "buy", "--power", "1.2"],
        ["analyze", "x.csv", "--conversion", "buy", "--mde", "0"],
        ["analyze", "x.csv", "--conversion", "buy", "--mde", "nan"],
        ["analyze", "x.csv", "--conversion", "buy", "--winsorize", "100"],
        ["analyze", "x.csv", "--conversion", "buy", "--winsorize", "10"],
        ["analyze", "x.csv", "--conversion", "buy", "--bootstrap", "-5"],
        ["analyze", "x.csv", "--conversion", "buy", "--split", "50"],
        ["analyze", "x.csv", "--conversion", "buy", "--split", "0:100"],
        ["analyze", "x.csv", "--conversion", "buy", "--fail-on", "everything"],
        ["analyze", "x.csv", "--conversion", "buy", "--guardrail", "x:sideways"],
        ["analyze", "x.csv", "--ratio", "clicks"],
        ["analyze", "x.csv", "--conversion", "buy", "--pre-days", "0"],
        ["analyze", "x.csv", "--conversion", "buy", "--baseline", "-1"],
        ["analyze", "x.csv", "--conversion", "buy", "--max-rows", "0"],
        ["plan", "--baseline", "0.1"],
        ["plan", "--baseline", "0", "--mde", "0.05"],
        ["plan", "--baseline", "0.1", "--mde", "0.05", "--daily-users", "0"],
        ["plan", "--baseline", "0.1", "--mde", "0.05", "--sd", "-2"],
        ["srm", "100", "-5"],
        ["srm", "100", "ten"],
        ["srm", "100", "100", "--threshold", "0"],
        ["funnel", "x.csv", "--steps", "only_one"],
        ["funnel", "x.csv", "--steps", "a,b", "--window-hours", "0"],
        ["retention", "x.csv", "--periods", "0"],
        ["retention", "x.csv", "--period", "year"],
        ["active", "x.csv", "--mau-days", "3"],
        ["simulate", "--out", "x.csv", "--users", "1"],
        ["simulate", "--out", "x.csv", "--days", "0"],
        ["simulate", "--out", "x.csv", "--base-rate", "0"],
        ["nonsense"],
    ],
)
def test_invalid_arguments_exit_2_with_a_usage_message(capsys, argv):
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "usage:" in err and "Traceback" not in err


def test_runtime_errors_are_one_plain_line(capsys, tmp_path):
    for argv in (
        ["analyze", str(tmp_path / "missing.csv"), "--conversion", "buy"],
        ["analyze", str(tmp_path), "--conversion", "buy"],
        ["funnel", str(tmp_path / "missing.csv"), "--steps", "a,b"],
        ["plan", "--baseline", "0.9", "--mde", "0.5"],
        ["plan", "--baseline", "5", "--mde", "0.1"],
        ["srm", "0", "0"],
        ["srm", "10", "10", "--split", "1:2:3"],
        ["simulate", "--out", str(tmp_path / "no" / "dir" / "x.csv")],
        ["simulate", "--out", str(tmp_path / "x.csv"), "--lift", "9"],
        ["simulate", "--out", str(tmp_path / "x.csv"), "--start", "soon"],
    ):
        code, out, err = run(capsys, *argv)
        assert code == 2, argv
        assert err.startswith("abkit: error: ") and err.count("\n") == 1 and "Traceback" not in err


def test_analyze_needs_a_metric(capsys, sim_log):
    code, _, err = run(capsys, "analyze", sim_log)
    assert code == 2 and "at least one metric" in err
    code, _, err = run(capsys, "analyze", sim_log, "--conversion", "purchase", "--start", "bogus")
    assert code == 2 and "could not read the date" in err


def test_analyze_text_json_and_files(capsys, sim_log, tmp_path):
    code, out, _ = run(capsys, "analyze", sim_log, "--conversion", "purchase", "--mde", "0.3")
    assert code == 0 and "DECISION: Ship" in out and "Gate failed" not in out
    md, page = tmp_path / "r.md", tmp_path / "r.html"
    code, out, _ = run(
        capsys, "analyze", sim_log, "--conversion", "purchase", "--revenue", "purchase",
        "--count", "page_view", "--ratio", "click/page_view", "--guardrail", "add_to_cart:down",
        "--mde", "0.3", "--bootstrap", "200", "--cuped", "--winsorize", "99", "--segments",
        "--json", "--markdown", str(md), "--html", str(page), "--title", "Checkout test",
    )  # fmt: skip
    data = json.loads(out)
    assert code == 0 and data["tool"] == "abkit" and data["version"] == __version__
    assert data["decision"]["verdict"] == "ship" and data["gate_failed"] == []
    assert len(data["metrics"]) == 5
    assert md.read_text(encoding="utf-8").startswith("# A/B test report")
    html_text = page.read_text(encoding="utf-8")
    assert "<title>Checkout test</title>" in html_text and "\r" not in html_text
    assert not [p for p in os.listdir(tmp_path) if p.endswith(".tmp")]  # no temp files left


def test_reports_to_stdout_and_unwritable_targets(capsys, sim_log, tmp_path):
    code, out, _ = run(capsys, "analyze", sim_log, "--conversion", "purchase", "--html", "-")
    assert code == 0 and out.startswith("<!doctype html>") and "DECISION:" not in out
    code, out, _ = run(capsys, "analyze", sim_log, "--conversion", "purchase", "--markdown", "-")
    assert code == 0 and out.startswith("# A/B test report")
    code, _, err = run(
        capsys, "analyze", sim_log, "--conversion", "purchase", "--html", str(tmp_path)
    )
    assert code == 2 and "is a folder" in err
    missing = tmp_path / "nope" / "r.html"
    code, _, err = run(
        capsys, "analyze", sim_log, "--conversion", "purchase", "--html", str(missing)
    )
    assert code == 2 and "folder not found" in err


def test_fail_on_gate(capsys, sim_log, aa_log, tmp_path):
    code, out, _ = run(capsys, "analyze", aa_log, "--conversion", "purchase", "--fail-on", "srm")
    assert code == 0
    code, out, _ = run(
        capsys, "analyze", aa_log, "--conversion", "purchase", "--fail-on", "srm,no-ship"
    )
    assert code == 1 and "Gate failed (--fail-on): no-ship" in out
    code, out, _ = run(
        capsys, "analyze", aa_log, "--conversion", "purchase", "--fail-on", "underpowered", "--json"
    )
    assert code == 1 and json.loads(out)["gate_failed"] == ["underpowered"]
    # A planned 90:10 split that arrives 50:50 is a sample ratio mismatch.
    code, out, _ = run(
        capsys,
        "analyze",
        sim_log,
        "--conversion",
        "purchase",
        "--split",
        "90:10",
        "--fail-on",
        "srm",
    )
    assert code == 1 and "Do not trust this result" in out and "Gate failed (--fail-on): srm" in out


def test_plan_command(capsys):
    code, out, _ = run(
        capsys, "plan", "--baseline", "0.10", "--mde", "0.05", "--daily-users", "5000"
    )
    assert code == 0 and "57,763 users" in out and "24 day(s)" in out and "28 days" in out
    code, out, _ = run(capsys, "plan", "--baseline", "0.10", "--mde", "-0.05", "--json")
    assert json.loads(out)["n_control"] > 50000
    code, out, _ = run(
        capsys, "plan", "--baseline", "25", "--mde", "0.02", "--sd", "80", "--split", "80:20"
    )
    assert code == 0 and "average" in out


def test_srm_command(capsys):
    code, out, _ = run(capsys, "srm", "44700", "45489")
    assert code == 0 and "WATCH" in out and "0.0086" in out
    code, out, _ = run(capsys, "srm", "50000", "52000")
    assert code == 0 and "FAIL" in out
    assert run(capsys, "srm", "50000", "52000", "--fail")[0] == 1
    assert run(capsys, "srm", "9000", "1000", "--split", "90:10", "--fail")[0] == 0
    code, out, _ = run(capsys, "srm", "100", "100", "100", "--json")
    assert json.loads(out)["status"] == "ok"


def test_product_metric_commands(capsys, sim_log):
    code, out, _ = run(capsys, "funnel", sim_log, "--steps", "page_view,add_to_cart,purchase")
    assert code == 0 and "Drop-off" in out and "add_to_cart" in out
    code, out, _ = run(
        capsys, "funnel", sim_log, "--steps", "page_view,purchase", "--window-hours", "1", "--json"
    )
    steps = json.loads(out)["steps"]
    assert steps[0]["users"] >= steps[1]["users"] > 0
    code, out, _ = run(capsys, "retention", sim_log, "--periods", "3", "--start", "2026-03-02")
    assert code == 0 and "Day 3" in out and "All cohorts" in out and "not zero" in out
    code, out, _ = run(capsys, "retention", sim_log, "--period", "week", "--periods", "2", "--json")
    assert json.loads(out)["period"] == "week"
    code, out, _ = run(capsys, "active", sim_log, "--mau-days", "14", "--last", "3")
    assert code == 0 and "DAU/MAU" in out and out.count("2026-03-") == 3
    code, out, _ = run(capsys, "tree", sim_log, "--event", "purchase", "--compare-halves")
    assert code == 0 and "Active users" in out and "Share of the move" in out
    code, out, _ = run(capsys, "tree", sim_log, "--event", "purchase", "--json")
    assert json.loads(out)["north_star"]["unit"] == "money"
    code, _, err = run(
        capsys, "funnel", sim_log, "--steps", "a,b", "--start", "2026-04-01", "--end", "2026-03-01"
    )
    assert code == 2 and "--start must be before --end" in err


def test_show_sql_needs_no_data(capsys):
    for argv, needle in (
        (["funnel", "none.csv", "--steps", "a,b,c", "--show-sql"], "ROW_NUMBER() OVER"),
        (["retention", "none.csv", "--show-sql"], "JOIN active AS a"),
        (["active", "none.csv", "--show-sql"], "LEAD(day) OVER"),
        (["tree", "none.csv", "--event", "buy", "--show-sql"], "COUNT(DISTINCT user_id)"),
    ):
        code, out, _ = run(capsys, *argv)
        assert code == 0 and needle in out and ":start" in out


def test_load_then_query_the_database(capsys, sim_log, tmp_path):
    db = tmp_path / "events.db"
    code, out, _ = run(capsys, "load", sim_log, "--db", str(db))
    assert code == 0 and "Loaded" in out and db.exists()
    code, _, err = run(capsys, "load", sim_log, "--db", str(db))
    assert code == 2 and "already exists" in err
    code, _, err = run(capsys, "load", sim_log, "--db", str(tmp_path))
    assert code == 2 and "is a folder" in err
    from_db = run(capsys, "analyze", str(db), "--conversion", "purchase", "--json")[1]
    from_csv = run(capsys, "analyze", sim_log, "--conversion", "purchase", "--json")[1]
    a, b = json.loads(from_db), json.loads(from_csv)
    assert a["metrics"] == b["metrics"] and a["srm"] == b["srm"] and a["input"]["kind"] == "sqlite"
    assert run(capsys, "funnel", str(db), "--steps", "page_view,purchase")[0] == 0


def test_simulate_is_deterministic(capsys, tmp_path):
    one, two = tmp_path / "1.csv", tmp_path / "2.csv"
    assert run(capsys, "simulate", "--out", str(one), "--users", "300", "--seed", "5")[0] == 0
    assert run(capsys, "simulate", "--out", str(two), "--users", "300", "--seed", "5")[0] == 0
    assert one.read_bytes() == two.read_bytes() and b"\r" not in one.read_bytes()
    code, out, _ = run(capsys, "simulate", "--out", "-", "--users", "50", "--seed", "6")
    assert code == 0 and out.startswith("user_id,timestamp,event,variant,value,segment\n")


def test_ctrl_c_exits_130(capsys, monkeypatch, sim_log):
    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli.experiment, "analyze", interrupt)
    code, _, err = run(capsys, "analyze", sim_log, "--conversion", "purchase")
    assert code == 130 and err.strip() == "abkit: interrupted"


def test_module_entry_point():
    import subprocess
    import sys

    out = subprocess.run(
        [sys.executable, "-m", "abkit", "srm", "1000", "1000"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert out.returncode == 0 and "OK" in out.stdout


def test_analyze_refuses_an_event_name_that_is_not_in_the_log(capsys, sim_log):
    """A typo used to read as a 0% metric and a 'keep running' verdict."""
    assert cli.main(["analyze", str(sim_log), "--conversion", "purchse"]) == 2
    err = capsys.readouterr().err
    assert "no event named 'purchse'" in err
    assert "purchase" in err
