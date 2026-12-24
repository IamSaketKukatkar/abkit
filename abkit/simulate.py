"""Generate a synthetic event log with a known, seeded ground truth.

This is for demos, tests and benchmarks only. Nothing it produces is real
data: it is a small model of a shop where users arrive over some days, are
split into control and treatment, view pages, click, add to cart and buy.
Because we choose the true lift, we can check that the analysis finds it.

Events written (one per row): ``page_view``, ``click``, ``add_to_cart``,
``purchase`` (with an order ``value``). Rows before the experiment start have
an empty ``variant``; they are the "pre-period" that CUPED uses.
"""

from __future__ import annotations

import csv
import math
import os
import random
import sys
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime

from abkit.events import DAY, InputError

HEADER = ("user_id", "timestamp", "event", "variant", "value", "segment")
SEGMENTS = (("mobile", 0.6, 0.75), ("desktop", 0.4, 1.4))  # name, share, rate multiplier


@dataclass(frozen=True)
class SimConfig:
    users: int = 20_000
    days: int = 14
    pre_days: int = 14
    base_rate: float = 0.10  # control share of users who purchase
    lift: float = 0.0  # true relative lift in the purchase rate
    treatment_share: float = 0.5
    lose_treatment: float = 0.0  # share of treatment users silently lost (creates SRM)
    novelty: float = 0.0  # extra lift on day 0 that fades to nothing by the last day
    start: str = "2026-03-02"  # a Monday
    seed: int = 0


def _poisson(rng: random.Random, lam: float) -> int:
    """Knuth's method; fine for the small averages used here."""
    if lam <= 0.0:
        return 0
    limit = math.exp(-min(lam, 50.0))
    k, p = 0, rng.random()
    while p > limit:
        k += 1
        p *= rng.random()
    return k


def validate(cfg: SimConfig) -> int:
    if cfg.users < 2:
        raise InputError("--users must be at least 2")
    if not 1 <= cfg.days <= 365:
        raise InputError("--days must be between 1 and 365")
    if not 0 <= cfg.pre_days <= 365:
        raise InputError("--pre-days must be between 0 and 365")
    if not 0.0 < cfg.base_rate < 0.5:
        raise InputError("--base-rate must be above 0 and below 0.5")
    if not -0.9 <= cfg.lift <= 2.0:
        raise InputError("--lift must be between -0.9 and 2")
    if not 0.0 < cfg.treatment_share < 1.0:
        raise InputError("--treatment-share must be strictly between 0 and 1")
    if not 0.0 <= cfg.lose_treatment < 1.0:
        raise InputError("--lose-treatment must be at least 0 and below 1")
    if not -0.9 <= cfg.novelty <= 5.0:
        raise InputError("--novelty must be between -0.9 and 5")
    try:
        start = datetime.fromisoformat(cfg.start).replace(tzinfo=UTC)
    except ValueError:
        raise InputError(f"could not read the start date {cfg.start!r}; use YYYY-MM-DD") from None
    return int(start.timestamp())


def rows(cfg: SimConfig):
    """Yield event rows. Deterministic for a given config."""
    start = validate(cfg)
    rng = random.Random(cfg.seed)
    seg_names = [s[0] for s in SEGMENTS]
    seg_weights = [s[1] for s in SEGMENTS]
    seg_mult = {s[0]: s[2] for s in SEGMENTS}
    iso = {}

    def stamp(ts: int) -> str:
        day = ts // DAY
        if day not in iso:
            iso[day] = datetime.fromtimestamp(day * DAY, tz=UTC).strftime("%Y-%m-%d")
        sec = ts % DAY
        return f"{iso[day]}T{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}Z"

    for u in range(cfg.users):
        uid = f"u{u:07d}"
        segment = rng.choices(seg_names, seg_weights)[0]
        # "Engagement": some users simply do more of everything, before and
        # during the experiment. This is what makes pre-period data useful.
        engagement = rng.lognormvariate(-0.32, 0.8)  # mean about 1
        variant = "treatment" if rng.random() < cfg.treatment_share else "control"
        arrive_day = rng.randrange(cfg.days)
        if variant == "treatment" and rng.random() < cfg.lose_treatment:
            continue
        # ---- pre-period (no variant) ----
        if cfg.pre_days and rng.random() < 0.7:
            for _ in range(_poisson(rng, 6.0 * engagement)):
                ts = start - rng.randrange(1, cfg.pre_days * DAY)
                yield (uid, stamp(ts), "page_view", "", "", segment)
            for _ in range(_poisson(rng, 0.25 * engagement * seg_mult[segment])):
                ts = start - rng.randrange(1, cfg.pre_days * DAY)
                amount = round(rng.lognormvariate(3.2, 0.6) * (0.5 + 0.5 * engagement), 2)
                yield (uid, stamp(ts), "purchase", "", amount, segment)
        # ---- experiment period ----
        lift = cfg.lift
        if cfg.novelty and cfg.days > 1:
            lift += cfg.novelty * (1.0 - arrive_day / (cfg.days - 1))
        if variant == "control":
            lift = 0.0
        rate = cfg.base_rate * seg_mult[segment] * min(engagement, 4.0)
        ts = start + arrive_day * DAY + rng.randrange(DAY)
        yield (uid, stamp(ts), "page_view", variant, "", segment)
        views = _poisson(rng, 2.0 * engagement)
        click_rate = min(0.9, 0.12 * engagement)
        day = arrive_day
        for i in range(views + 1):
            if i:
                ts += rng.randrange(20, 600)
                yield (uid, stamp(ts), "page_view", variant, "", segment)
            if rng.random() < click_rate:
                yield (uid, stamp(ts + 5), "click", variant, "", segment)
        # Adding to cart does not depend on the variant; the treatment only
        # changes how many carts turn into a purchase, so the true relative
        # lift in the purchase rate is exactly ``lift``.
        cart_rate = min(0.9, 2.5 * rate)
        if rng.random() < cart_rate:
            ts += rng.randrange(30, 900)
            yield (uid, stamp(ts), "add_to_cart", variant, "", segment)
            if rng.random() < min(1.0, rate / cart_rate * (1.0 + lift)):
                ts += rng.randrange(60, 3600)
                amount = round(rng.lognormvariate(3.2, 0.6) * (0.5 + 0.5 * engagement), 2)
                yield (uid, stamp(ts), "purchase", variant, amount, segment)
        # ---- return visits on later days (for retention) ----
        for later in range(day + 1, cfg.days):
            gap = later - day
            if rng.random() < min(0.9, 0.3 * engagement / math.sqrt(gap)):
                ts = start + later * DAY + rng.randrange(DAY)
                yield (uid, stamp(ts), "page_view", variant, "", segment)


def write_csv(cfg: SimConfig, out: str) -> int:
    """Write the log to ``out`` (``-`` for standard output). Returns the
    number of rows. Files are written to a temporary name first and renamed,
    so a crash never leaves half a file behind."""
    validate(cfg)
    count = 0
    if out == "-":
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(HEADER)
        for row in rows(cfg):
            writer.writerow(row)
            count += 1
        return count
    folder = os.path.dirname(os.path.abspath(out))
    if not os.path.isdir(folder):
        raise InputError(f"folder not found: {folder}")
    try:
        fd, tmp = tempfile.mkstemp(dir=folder, prefix=".abkit-", suffix=".tmp")
    except OSError as exc:
        raise InputError(f"could not write to {folder}: {exc.strerror or exc}") from None
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh, lineterminator="\n")
            writer.writerow(HEADER)
            for row in rows(cfg):
                writer.writerow(row)
                count += 1
        os.replace(tmp, out)
    except OSError as exc:
        raise InputError(f"could not write {out}: {exc.strerror or exc}") from None
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return count
