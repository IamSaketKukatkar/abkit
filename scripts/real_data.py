"""Run abkit on real public data and write docs/REAL_DATA.md.

Three datasets, all downloaded over https and never committed:

1. Cookie Cats: a real mobile-game A/B test (90,189 players).
2. Retailrocket: a real e-commerce event log (2.76 million events).
3. UC Berkeley admissions, 1973: the textbook Simpson's paradox table.

    python scripts/real_data.py --data-dir data
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import random
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fetch import fetch  # noqa: E402

from abkit import decision, events, experiment, guardrails, metrics, report, stats  # noqa: E402

SOURCES = {
    "cookie_cats": {
        "url": "https://raw.githubusercontent.com/ryanschaub/Mobile-Games-A-B-Testing-with-Cookie-Cats/"
        "ad75e91cd0d5a6e6ca2197e4d8f2ed65a2994e54/cookie_cats.csv",
        "sha256": "5ab54d761fbddcd50de7b88e4eaf7837cba4569474f50c043a4d17ee342c46bd",
        "max_bytes": 5_000_000,
        "file": "cookie_cats/cookie_cats.csv",
    },
    "retailrocket": {
        "url": "https://huggingface.co/datasets/DanielKiani/RetailRocket-Recommender-Data/resolve/"
        "8fd99d33aec35ddce7cbcf5f94d9e51f644be5ca/data/RetailRocket-Recommender-Data/data/events.csv",
        "sha256": "3745aa83238b1e6d44d8fda209807899f420084398f94ddf745f3cbcfecbf9e7",
        "max_bytes": 120_000_000,
        "file": "retailrocket/events.csv",
    },
    "ucb": {
        "url": "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/datasets/UCBAdmissions.csv",
        "sha256": "92ae5a362fd3a09847ee388823286381b847b48fd1c9a1eca387c987a1b5eba3",
        "max_bytes": 100_000,
        "file": "ucb_admissions/UCBAdmissions.csv",
    },
}

PLACEHOLDER_TIME = "2017-01-01T00:00:00Z"  # the Cookie Cats file has no timestamps


def cookie_cats(data_dir: Path) -> dict:
    src = data_dir / SOURCES["cookie_cats"]["file"]
    log = data_dir / "cookie_cats" / "events.csv"
    players = 0
    top_rounds = []
    with (
        open(src, encoding="utf-8", newline="") as fin,
        open(log, "w", encoding="utf-8", newline="") as fout,
    ):
        out = csv.writer(fout, lineterminator="\n")
        out.writerow(["user_id", "timestamp", "event", "variant", "value"])
        for row in csv.DictReader(fin):
            players += 1
            uid, variant = row["userid"], row["version"]
            out.writerow([uid, PLACEHOLDER_TIME, "install", variant, ""])
            rounds = int(row["sum_gamerounds"])
            top_rounds.append(rounds)
            if rounds > 0:
                out.writerow([uid, PLACEHOLDER_TIME, "rounds", variant, rounds])
            if row["retention_1"] == "True":
                out.writerow([uid, PLACEHOLDER_TIME, "retained_d1", variant, ""])
            if row["retention_7"] == "True":
                out.writerow([uid, PLACEHOLDER_TIME, "retained_d7", variant, ""])
    conn, info = events.open_log(str(log))
    cfg = experiment.Config(
        conversions=["retained_d7", "retained_d1"],
        revenues=["rounds"],
        control="gate_30",
        treatment="gate_40",
        mde=0.05,
        winsorize=99.0,
        bootstrap=2000,
        seed=1,
        no_time=True,
    )
    result = experiment.analyze(conn, info, cfg)
    result["input"]["source"] = "cookie_cats/events.csv (converted from cookie_cats.csv)"
    verdict = decision.decide(result)

    # The published analysis reports "the share of bootstrap resamples in
    # which gate_30 has the higher retention". Same quantity, 2,000 resamples.
    rng = random.Random(1)
    shares = {}
    for m in result["metrics"][:2]:
        r = m["result"]
        wins = 0
        for _ in range(2000):
            a = stats.binomial_draw(rng, r["n_a"], r["mean_a"]) / r["n_a"]
            b = stats.binomial_draw(rng, r["n_b"], r["mean_b"]) / r["n_b"]
            wins += a > b
        shares[m["key"]] = wins / 2000
    top_rounds.sort()
    return {
        "players": players,
        "result": result,
        "decision": verdict,
        "report": report.experiment_text(result, verdict),
        "bootstrap_share_gate30_higher": shares,
        "largest_rounds": top_rounds[-3:],
    }


def retailrocket(data_dir: Path) -> dict:
    src = data_dir / SOURCES["retailrocket"]["file"]
    db = data_dir / "retailrocket" / "events.db"
    if db.exists():
        db.unlink()
    t0 = time.perf_counter()
    conn = events.new_database(str(db))
    info = events.load_csv(conn, str(src), {"user_id": "visitorid"})
    events.create_indexes(conn)
    load_seconds = time.perf_counter() - t0
    start, end = events.time_range(conn)
    end += 1
    by_event = dict(conn.execute("SELECT event, COUNT(*) FROM events GROUP BY event").fetchall())
    visitors = conn.execute("SELECT COUNT(DISTINCT user_id) FROM events").fetchone()[0]
    steps = ["view", "addtocart", "transaction"]
    funnel_all = metrics.funnel(conn, steps, start, end)
    funnel_day = metrics.funnel(conn, steps, start, end, 24 * 3600)
    weekly = metrics.retention(conn, start, end, "week", 8)
    daily = metrics.retention(conn, start, end, "day", 7)
    active = metrics.active_users(conn, start, end, 28)
    tree = metrics.metric_tree(conn, "transaction", start, end)
    mid = start + (end - start) // 2
    change = metrics.tree_change(
        metrics.metric_tree(conn, "transaction", start, mid),
        metrics.metric_tree(conn, "transaction", mid, end),
    )
    conn.close()
    return {
        "rows": info.rows,
        "bad_rows": info.bad_rows,
        "visitors": visitors,
        "by_event": by_event,
        "first": events.format_ts(start),
        "last": events.format_ts(end - 1),
        "load_seconds": load_seconds,
        "funnel_text": report.funnel_text(funnel_all),
        "funnel_24h_text": report.funnel_text(funnel_day),
        "funnel": [s.to_dict() for s in funnel_all],
        "funnel_24h": [s.to_dict() for s in funnel_day],
        "weekly_text": report.retention_text(weekly),
        "weekly_average": weekly.average(),
        "daily_average": daily.average(),
        "active_text": report.active_text(active, last=7),
        "active": {k: v for k, v in active.to_dict().items() if k != "days"},
        "tree_text": report.tree_text(tree, change),
    }


def ucb(data_dir: Path) -> dict:
    counts: dict[tuple[str, str], dict[str, int]] = {}
    with open(data_dir / SOURCES["ucb"]["file"], encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            cell = counts.setdefault((row["Dept"], row["Gender"]), {})
            cell[row["Admit"]] = int(row["Freq"])
    segs, rows = [], []
    tot = {"Male": [0, 0], "Female": [0, 0]}
    for dept in sorted({d for d, _ in counts}):
        m, f = counts[(dept, "Male")], counts[(dept, "Female")]
        nm, nf = m["Admitted"] + m["Rejected"], f["Admitted"] + f["Rejected"]
        tot["Male"][0] += m["Admitted"]
        tot["Male"][1] += nm
        tot["Female"][0] += f["Admitted"]
        tot["Female"][1] += nf
        segs.append(guardrails.Segment(dept, nm, m["Admitted"] / nm, nf, f["Admitted"] / nf))
        rows.append([dept, nm, m["Admitted"] / nm, nf, f["Admitted"] / nf])
    check = guardrails.simpson_check(segs)
    overall = stats.two_proportion_ztest(
        tot["Male"][0], tot["Male"][1], tot["Female"][0], tot["Female"][1]
    )
    return {
        "rows": rows,
        "men": tot["Male"],
        "women": tot["Female"],
        "overall_p": overall.p_value,
        "simpson": check.to_dict(),
    }


def pc(x, d=1, signed=False):
    return decision.pct(x, d, signed)


def render(r: dict) -> str:
    cc, rr, u, m = r["cookie_cats"], r["retailrocket"], r["ucb"], r["meta"]
    res = cc["result"]
    d7, d1, rounds = res["metrics"][0], res["metrics"][1], res["metrics"][2]
    sh = cc["bootstrap_share_gate30_higher"]
    L = [
        "# Real public data",
        "",
        f"Recorded {m['date']} on {m['machine']} (Python {m['python']}). Reproduce with "
        "`python scripts/real_data.py --data-dir data` (downloads about 97 MB; nothing is "
        "committed to this repository).",
        "",
        "## 1. Cookie Cats: a real mobile-game A/B test",
        "",
        "**What it is.** Cookie Cats is a puzzle game by Tactile Entertainment. The "
        "experiment moved the first 'gate' in the game from level 30 "
        "(`gate_30`, control) to level 40 (`gate_40`, treatment). The file has one row per "
        f"player: {cc['players']:,} players, the group, game rounds played in the first 14 "
        "days, and whether the player came back 1 day and 7 days after installing.",
        "",
        "**Source.** `"
        + SOURCES["cookie_cats"]["url"]
        + "` (SHA-256 `"
        + SOURCES["cookie_cats"]["sha256"][:16]
        + "...`). The data was released for a DataCamp "
        "project and is also on Kaggle. **Licence: not stated** in the repository it was "
        "downloaded from (Kaggle lists it as 'Unknown'), so it is not redistributed here.",
        "",
        "**How it was fed to abkit.** The file is a per-player table, not an event log, so the "
        "script turns each player into events: `install`, `retained_d1`, `retained_d7`, and "
        "`rounds` with the number of rounds as its value. The file has no timestamps, so every "
        "event gets the same placeholder time and abkit is run with `--no-time`: the "
        "day-by-day checks are skipped rather than faked.",
        "",
        "```",
        cc["report"].rstrip(),
        "```",
        "",
        "**What the data says.**",
        "",
        f"- 7-day retention is lower with the gate at level 40: {pc(d7['result']['mean_a'], 2)} "
        f"vs {pc(d7['result']['mean_b'], 2)}, a relative change of {pc(d7['result']['lift'], 1, True)} "
        f"(95% interval {pc(d7['result']['lift_ci_low'], 1, True)} to {pc(d7['result']['lift_ci_high'], 1, True)}, "
        f"p = {decision.pval(d7['result']['p_value'])}).",
        f"- 1-day retention is also lower ({pc(d1['result']['mean_a'], 2)} vs {pc(d1['result']['mean_b'], 2)}) "
        f"but not reliably so: p = {decision.pval(d1['result']['p_value'])}, "
        f"{decision.pval(d1['p_adjusted']['benjamini_hochberg'])} after correcting for the two "
        "secondary metrics.",
        f"- Game rounds per player: one player logged {cc['largest_rounds'][-1]:,} rounds (the next "
        f"highest are {cc['largest_rounds'][-2]:,} and {cc['largest_rounds'][-3]:,}). Uncapped, "
        f"the lift is {pc(rounds['winsor']['raw']['lift'], 1, True)} (p = "
        f"{decision.pval(rounds['winsor']['raw']['p_value'])}); capped at the 99th percentile "
        f"({rounds['winsor']['cap']:.0f} rounds) it is {pc(rounds['result']['lift'], 1, True)} "
        f"(p = {decision.pval(rounds['result']['p_value'])}). Either way there is no reliable "
        "difference in rounds played.",
        f"- **Sample ratio.** {res['srm']['observed'][0]:,} vs {res['srm']['observed'][1]:,} players. "
        f"For a 50/50 split the chi-square p-value is {decision.pval(res['srm']['p_value'])}: "
        "unusual (below 0.01) but above the strict alarm level of 0.0005, so abkit reports it "
        "as 'watch', not 'fail'. The planned split is not documented with the data; if it was "
        "not 50/50 this check does not apply.",
        "",
        "**Compared with the published analysis.** The DataCamp project notebook "
        "(executed copy: <https://github.com/veeralakrishna/DataCamp-Project-Solutions-Python/"
        "blob/master/Mobile%20Games%20A/B%20Testing%20with%20Cookie%20Cats/notebook.ipynb>) reports:",
        "",
        "| Quantity | Published notebook | abkit |",
        "|---|---|---|",
        f"| 1-day retention, gate_30 / gate_40 | 0.448188 / 0.442283 | {d1['result']['mean_a']:.6f} / {d1['result']['mean_b']:.6f} |",
        f"| 7-day retention, gate_30 / gate_40 | 0.190201 / 0.182000 | {d7['result']['mean_a']:.6f} / {d7['result']['mean_b']:.6f} |",
        f"| Share of bootstrap resamples where gate_30 has higher 1-day retention | 0.946 (500 resamples, their run) | {sh['conversion:retained_d1']:.3f} (2,000 resamples, seed 1) |",
        f"| Same for 7-day retention | 1.0 | {sh['conversion:retained_d7']:.3f} |",
        "| Recommendation | do not move the gate from level 30 to level 40 | "
        + cc["decision"]["headline"]
        + " (do not ship gate_40) |",
        "",
        "The conclusion is the same. Three honest differences in how it is reached:",
        "",
        '1. The notebook reads the bootstrap share ("96% of resamples favour gate_30") as '
        "a probability that gate_30 is better. abkit reports a two-sided p-value and an "
        "interval instead, and on 1-day retention it says the evidence is not strong enough "
        f"(p = {decision.pval(d1['result']['p_value'])}), where a reader of the notebook might "
        "take 0.946 as near-proof.",
        "2. The notebook does not check the sample ratio. abkit flags the 44,700 / 45,489 "
        "split as worth a look.",
        "3. The notebook looks at two retention metrics without a multiple-comparison "
        "correction. abkit declares 7-day retention primary and corrects the others.",
        "",
        "## 2. Retailrocket: a real e-commerce event log",
        "",
        "**What it is.** The 'Retailrocket recommender system dataset': one row per "
        "behaviour event, where a visitor views an item, adds it to the cart, or completes a "
        "transaction, with the visitor id and a millisecond timestamp.",
        "",
        "**Source.** `"
        + SOURCES["retailrocket"]["url"]
        + "` (SHA-256 `"
        + SOURCES["retailrocket"]["sha256"][:16]
        + "...`), a mirror of the Kaggle dataset "
        "'Retailrocket recommender system dataset'. The mirror states no licence; Kaggle "
        "lists the original as **CC BY-NC-SA 4.0** (non-commercial, share-alike), so the file "
        "is downloaded at run time and not committed.",
        "",
        f"**Loaded:** {rr['rows']:,} events ({rr['bad_rows']} unreadable), {rr['visitors']:,} visitors, "
        f"{rr['first']} to {rr['last']} UTC: "
        + ", ".join(
            f"{v:,} `{k}`" for k, v in sorted(rr["by_event"].items(), key=lambda kv: -kv[1])
        )
        + ". There is no experiment and no price in this file, so it is used for the product "
        "metrics only.",
        "",
        "### Funnel: view, add to cart, transaction (any time later)",
        "",
        "```",
        rr["funnel_text"],
        "```",
        "",
        "### The same funnel, all three steps within 24 hours of the first view",
        "",
        "```",
        rr["funnel_24h_text"],
        "```",
        "",
        "### Weekly cohort retention (share of each week's new visitors seen again N weeks later)",
        "",
        "```",
        rr["weekly_text"],
        "```",
        "",
        "### Active users (last 7 days of the data)",
        "",
        "```",
        rr["active_text"],
        "```",
        "",
        "### Metric tree for transactions",
        "",
        "```",
        rr["tree_text"],
        "```",
        "",
        "**What the data says.** Almost all visitors only browse: "
        f"{pc(rr['funnel'][1]['share_of_first'], 2)} of viewers ever add to cart and "
        f"{pc(rr['funnel'][2]['share_of_first'], 2)} ever buy, but "
        f"{pc(rr['funnel'][2]['share_of_previous'], 1)} of those who add to cart go on to buy. "
        f"Retention is very low: {pc(rr['weekly_average'][1], 2)} of new visitors are seen again "
        f"the following week, and stickiness (DAU/MAU) is {pc(rr['active']['stickiness'], 1)}. "
        "This is a shop people visit once, so the biggest lever in the tree is the share of "
        "visitors who convert, not how often they return. The last day in the file is "
        "incomplete, which is why its DAU is so low.",
        "",
        "## 3. UC Berkeley admissions, 1973: Simpson's paradox on real numbers",
        "",
        "**Source.** `" + SOURCES["ucb"]["url"] + "`, the `UCBAdmissions` table that ships "
        "with R (aggregate admissions for the six largest departments; public aggregate data, "
        "24 rows).",
        "",
        "Treat men as group A and women as group B, with 'admitted' as the conversion:",
        "",
        "| Department | Men applied | Men admitted | Women applied | Women admitted |",
        "|---|---|---|---|---|",
    ]
    for dept, nm, pm, nf, pf in u["rows"]:
        L.append(f"| {dept} | {nm:,} | {pc(pm, 1)} | {nf:,} | {pc(pf, 1)} |")
    s = u["simpson"]
    L += [
        f"| **All six** | {u['men'][1]:,} | **{pc(u['men'][0] / u['men'][1], 1)}** | {u['women'][1]:,} | **{pc(u['women'][0] / u['women'][1], 1)}** |",
        "",
        f"Overall, women were admitted {abs(s['pooled_diff']) * 100:.1f} percentage points less "
        f"often than men (p = {decision.pval(u['overall_p'])}). But women had the higher "
        f"admission rate in {s['segments_up']} of the 6 departments, and after re-weighting "
        f"each department by its size the difference is {s['stratified_diff'] * 100:+.1f} points "
        "in favour of women. `simpson_check` reports `mix_shift = "
        f"{s['mix_shift']}`: the overall gap comes from *where* people applied (women applied "
        "more to departments that reject most applicants), not from how each department "
        "treated them. In an A/B test the same thing happens when the two groups contain "
        "different mixes of platforms or countries.",
        "",
    ]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    args = ap.parse_args()
    data_dir = Path(args.data_dir)
    for name, src in SOURCES.items():
        dest = data_dir / src["file"]
        how = fetch(src["url"], str(dest), src["sha256"], src["max_bytes"])
        print(f"{name}: {how} ({dest.stat().st_size:,} bytes)", flush=True)
    results = {
        "meta": {
            "date": date.today().isoformat(),
            "machine": f"{platform.system()} {platform.machine()}",
            "python": platform.python_version(),
        },
        "cookie_cats": cookie_cats(data_dir),
        "retailrocket": retailrocket(data_dir),
        "ucb": ucb(data_dir),
    }
    (ROOT / "docs" / "REAL_DATA.md").write_text(render(results) + "\n", encoding="utf-8")
    slim = json.loads(json.dumps(results))
    slim["cookie_cats"]["result"].pop("daily", None)
    (ROOT / "docs" / "real_data.json").write_text(
        json.dumps(slim, indent=2) + "\n", encoding="utf-8"
    )
    print("wrote docs/REAL_DATA.md and docs/real_data.json")


if __name__ == "__main__":
    main()
