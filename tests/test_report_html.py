import base64
import hashlib
import re

from abkit import decision, events, experiment, html, report
from abkit.experiment import Config

EVIL = '<script>alert("x")</script>'
EVIL_ATTR = '"><img src=x onerror=alert(1)>'


def hostile_result(write_log):
    rows = []
    for i in range(60):
        variant = EVIL if i % 2 else EVIL_ATTR
        seg = "<b>seg</b>" if i % 3 else "a|b & c"
        rows.append((f"u{i}", f"2026-03-{1 + i % 9:02d}T10:00:00Z", "visit", variant, "", seg))
        if i % 4 == 0:
            rows.append((f"u{i}", f"2026-03-{1 + i % 9:02d}T11:00:00Z", EVIL, variant, "3", seg))
    conn, info = events.open_log(write_log(rows))
    info.source = "<i>log & more</i>.csv"
    cfg = Config(
        conversions=[EVIL], revenues=[EVIL], segments=True, control=EVIL_ATTR, treatment=EVIL
    )
    result = experiment.analyze(conn, info, cfg)
    return result, decision.decide(result)


def test_html_escapes_everything_from_the_data(write_log):
    result, verdict = hostile_result(write_log)
    page = html.experiment_html(result, verdict, title="<title> & co")
    assert "<script" not in page.lower()
    assert "<img" not in page.lower() and "<b>" not in page and "<i>" not in page
    assert "onerror=alert(1)&gt;" in page  # present only as inert, escaped text
    assert "&lt;script&gt;" in page and "&lt;title&gt; &amp; co" in page
    # No attribute was broken out of: every tag is one this module writes.
    tags = set(re.findall(r"<([a-zA-Z0-9]+)", page))
    assert tags <= {
        "html", "head", "meta", "title", "style", "body", "main", "h1", "h2", "p", "div", "span",
        "ul", "li", "table", "thead", "tbody", "tr", "th", "td", "svg", "g", "line", "text",
        "circle", "path", "footer",
    }  # fmt: skip
    assert "style=" not in page and "href" not in page and "javascript:" not in page.lower()


def test_html_csp_is_strict_and_matches_the_stylesheet(write_log):
    result, verdict = hostile_result(write_log)
    page = html.experiment_html(result, verdict)
    csp = re.search(r'http-equiv="Content-Security-Policy" content="([^"]+)"', page).group(1)
    assert "default-src &#x27;none&#x27;" in csp
    assert "unsafe" not in csp and "script-src" not in csp
    style = re.search(r"<style>(.*?)</style>", page, re.S).group(1)
    digest = base64.b64encode(hashlib.sha256(style.encode("utf-8")).digest()).decode()
    assert f"sha256-{digest}" in csp
    assert page.count("<style>") == 1
    # Nothing is loaded from anywhere.
    assert "http://" not in page and "https://" not in page and "url(" not in page
    assert page.startswith("<!doctype html>") and 'charset="utf-8"' in page


def test_html_tables_scroll_instead_of_overflowing(write_log):
    result, verdict = hostile_result(write_log)
    page = html.experiment_html(result, verdict)
    assert ".tw{overflow-x:auto}" in page and "overflow-wrap:anywhere" in page
    assert page.count("<table") == page.count('<div class="tw"><table')
    assert 'name="viewport"' in page


def test_markdown_escapes_pipes_and_text_report_is_plain(write_log):
    result, verdict = hostile_result(write_log)
    md = report.experiment_markdown(result, verdict)
    row = next(line for line in md.splitlines() if line.startswith("| a\\|b & c"))
    assert row.count(" | ") == 7  # the pipe inside the segment name did not add a column
    text = report.experiment_text(result, verdict)
    assert "DECISION:" in text and EVIL in text  # plain text is not HTML: nothing to escape


def test_table_helper_and_formatters():
    plain = report.table(["A", "Bee"], [["1", "22"], ["333", "4"]])
    assert plain.splitlines()[1] == "---  ---"
    assert report.table(["A"], [], markdown=True) == "| A |\n|---|"
    assert report.seconds(None) == "n/a" and report.seconds(30) == "30 s"
    assert report.seconds(600) == "10.0 min" and report.seconds(7200) == "2.0 h"
    assert report.seconds(3 * 86400) == "3.0 d"
    assert decision.pct(0.1234, 1, True) == "+12.3%" and decision.pct(None) == "n/a"
    assert decision.pval(0.00001234) == "1.2e-05" and decision.pval(0.5) == "0.5000"
    assert (
        decision.num(0) == "0"
        and decision.num(123456.7) == "123,457"
        and decision.num(None) == "n/a"
    )


def test_charts_handle_missing_data():
    assert html.forest_svg([]) == ""
    assert html.pvalue_svg([], 0.05) == "" and html.lift_svg([]) == ""
    one = [{"day": 20000, "naive_p": 0.5, "always_valid_p": 1.0, "cumulative_lift": 0.1,
            "n_control": 5, "n_treatment": 5}]  # fmt: skip
    assert html.pvalue_svg(one, 0.05) == ""  # a line needs two points
    flat = [dict(one[0], day=20000 + i, cumulative_lift=0.0, naive_p=1.0) for i in range(3)]
    assert "<svg" in html.lift_svg(flat) and "<svg" in html.pvalue_svg(flat, 0.05)
