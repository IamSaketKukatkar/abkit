# Real public data

Recorded 2026-12-24 on Darwin arm64 (Python 3.12.16). Reproduce with `python scripts/real_data.py --data-dir data` (downloads about 97 MB; nothing is committed to this repository).

## 1. Cookie Cats: a real mobile-game A/B test

**What it is.** Cookie Cats is a puzzle game by Tactile Entertainment. The experiment moved the first 'gate' in the game from level 30 (`gate_30`, control) to level 40 (`gate_40`, treatment). The file has one row per player: 90,189 players, the group, game rounds played in the first 14 days, and whether the player came back 1 day and 7 days after installing.

**Source.** `https://raw.githubusercontent.com/ryanschaub/Mobile-Games-A-B-Testing-with-Cookie-Cats/ad75e91cd0d5a6e6ca2197e4d8f2ed65a2994e54/cookie_cats.csv` (SHA-256 `5ab54d761fbddcd5...`). The data was released for a DataCamp project and is also on Kaggle. **Licence: not stated** in the repository it was downloaded from (Kaggle lists it as 'Unknown'), so it is not redistributed here.

**How it was fed to abkit.** The file is a per-player table, not an event log, so the script turns each player into events: `install`, `retained_d1`, `retained_d7`, and `rounds` with the number of rounds as its value. The file has no timestamps, so every event gets the same placeholder time and abkit is run with `--no-time`: the day-by-day checks are skipped rather than faked.

```
abkit 0.1.0  A/B test report
Input: cookie_cats/events.csv (converted from cookie_cats.csv) (233,318 events)
Window: the log has no usable timestamps (--no-time)
Groups: control = gate_30 (44,700 users), treatment = gate_40 (45,489 users)

DECISION: Do not ship

  Why:
  - Conversion to 'retained_d7': 19.02% in control, 18.20% in treatment (-4.3% relative,
    95% interval -6.9% to -1.7%, p = 0.0016).
  - The experiment reached its planned size (27,241 users in control for a 5.0% minimum
    detectable effect), so the ordinary test can be read once, now.
  - The treatment is reliably worse (p = 0.0016, below 0.05).

  Caveats:
  - The split is slightly off: 44,700 users in gate_30 and 45,489 in gate_40 (planned
    50.0% / 50.0%, chi-square p = 0.0086). That is below the usual alarm level but worth
    a look at how users were assigned and logged.
  - The log has no usable timestamps (--no-time), so the day-by-day checks (peeking-safe
    p-value, novelty, duration) were skipped.

Checks
Check                Status   Detail
-------------------  -------  ------------------------------------------------------------------------
Sample ratio (SRM)   WATCH    44,700 vs 45,489 users; planned 50%/50%; p = 0.0086
Planned sample size  REACHED  44,700 of 27,241 users per group for a 5.0% effect; detectable now: 3.9%

Metrics
Metric                        Role       Control  Treatment  Lift   95% interval    p       p (BH)  Method
----------------------------  ---------  -------  ---------  -----  --------------  ------  ------  ---------------------
Conversion to 'retained_d7'   primary    19.02%   18.20%     -4.3%  -6.9% to -1.7%  0.0016  -       two-proportion z-test
Conversion to 'retained_d1'   secondary  44.82%   44.23%     -1.3%  -2.8% to +0.1%  0.0744  0.1488  two-proportion z-test
Value per user from 'rounds'  secondary  49.14    48.85      -0.6%  -2.8% to +1.7%  0.6152  0.6152  Welch's t-test

- Value per user from 'rounds': bootstrap 95% interval for the lift -2.7% to +1.5%
  (percentile bootstrap (2000 resamples)).
```

**What the data says.**

- 7-day retention is lower with the gate at level 40: 19.02% vs 18.20%, a relative change of -4.3% (95% interval -6.9% to -1.7%, p = 0.0016).
- 1-day retention is also lower (44.82% vs 44.23%) but not reliably so: p = 0.0744, 0.1488 after correcting for the two secondary metrics.
- Game rounds per player: one player logged 49,854 rounds (the next highest are 2,961 and 2,640). Uncapped, the lift is -2.2% (p = 0.3759); capped at the 99th percentile (493 rounds) it is -0.6% (p = 0.6152). Either way there is no reliable difference in rounds played.
- **Sample ratio.** 44,700 vs 45,489 players. For a 50/50 split the chi-square p-value is 0.0086: unusual (below 0.01) but above the strict alarm level of 0.0005, so abkit reports it as 'watch', not 'fail'. The planned split is not documented with the data; if it was not 50/50 this check does not apply.

**Compared with the published analysis.** The DataCamp project notebook (executed copy: <https://github.com/veeralakrishna/DataCamp-Project-Solutions-Python/blob/master/Mobile%20Games%20A/B%20Testing%20with%20Cookie%20Cats/notebook.ipynb>) reports:

| Quantity | Published notebook | abkit |
|---|---|---|
| 1-day retention, gate_30 / gate_40 | 0.448188 / 0.442283 | 0.448188 / 0.442283 |
| 7-day retention, gate_30 / gate_40 | 0.190201 / 0.182000 | 0.190201 / 0.182000 |
| Share of bootstrap resamples where gate_30 has higher 1-day retention | 0.946 (500 resamples, their run) | 0.961 (2,000 resamples, seed 1) |
| Same for 7-day retention | 1.0 | 0.999 |
| Recommendation | do not move the gate from level 30 to level 40 | Do not ship (do not ship gate_40) |

The conclusion is the same. Three honest differences in how it is reached:

1. The notebook reads the bootstrap share ("96% of resamples favour gate_30") as a probability that gate_30 is better. abkit reports a two-sided p-value and an interval instead, and on 1-day retention it says the evidence is not strong enough (p = 0.0744), where a reader of the notebook might take 0.946 as near-proof.
2. The notebook does not check the sample ratio. abkit flags the 44,700 / 45,489 split as worth a look.
3. The notebook looks at two retention metrics without a multiple-comparison correction. abkit declares 7-day retention primary and corrects the others.

## 2. Retailrocket: a real e-commerce event log

**What it is.** The 'Retailrocket recommender system dataset': one row per behaviour event, where a visitor views an item, adds it to the cart, or completes a transaction, with the visitor id and a millisecond timestamp.

**Source.** `https://huggingface.co/datasets/DanielKiani/RetailRocket-Recommender-Data/resolve/8fd99d33aec35ddce7cbcf5f94d9e51f644be5ca/data/RetailRocket-Recommender-Data/data/events.csv` (SHA-256 `3745aa83238b1e6d...`), a mirror of the Kaggle dataset 'Retailrocket recommender system dataset'. The mirror states no licence; Kaggle lists the original as **CC BY-NC-SA 4.0** (non-commercial, share-alike), so the file is downloaded at run time and not committed.

**Loaded:** 2,756,101 events (0 unreadable), 1,407,580 visitors, 2015-05-03 03:00:04 to 2015-09-18 02:59:47 UTC: 2,664,312 `view`, 69,332 `addtocart`, 22,457 `transaction`. There is no experiment and no price in this file, so it is used for the product metrics only.

### Funnel: view, add to cart, transaction (any time later)

```
Step  Event        Users      Of step 1  Of previous  Drop-off  Median time from step 1
----  -----------  ---------  ---------  -----------  --------  -----------------------
1     view         1,404,179  100.00%    100.00%      -         -
2     addtocart    32,934     2.35%      2.35%        97.65%    3.7 min
3     transaction  9,952      0.71%      30.22%       69.78%    23.5 min
```

### The same funnel, all three steps within 24 hours of the first view

```
Step  Event        Users      Of step 1  Of previous  Drop-off  Median time from step 1
----  -----------  ---------  ---------  -----------  --------  -----------------------
1     view         1,404,179  100.00%    100.00%      -         -
2     addtocart    28,267     2.01%      2.01%        97.99%    2.5 min
3     transaction  7,924      0.56%      28.03%       71.97%    14.2 min
```

### Weekly cohort retention (share of each week's new visitors seen again N weeks later)

```
Cohort       Users      Week 0  Week 1  Week 2  Week 3  Week 4  Week 5  Week 6  Week 7  Week 8
-----------  ---------  ------  ------  ------  ------  ------  ------  ------  ------  ------
2015-04-27   7,865      100.0%  9.5%    4.1%    3.0%    2.1%    1.9%    1.6%    1.5%    1.2%
2015-05-04   71,389     100.0%  4.8%    2.8%    2.1%    1.6%    1.3%    1.3%    1.1%    1.0%
2015-05-11   76,662     100.0%  4.3%    2.1%    1.7%    1.2%    1.1%    1.0%    0.8%    0.9%
2015-05-18   78,427     100.0%  3.5%    1.9%    1.3%    1.1%    1.0%    0.8%    0.8%    0.8%
2015-05-25   73,231     100.0%  3.4%    1.6%    1.2%    1.0%    0.9%    0.9%    0.8%    0.8%
2015-06-01   72,714     100.0%  3.4%    1.8%    1.3%    1.0%    0.9%    0.9%    0.8%    0.7%
2015-06-08   66,586     100.0%  3.4%    1.7%    1.2%    1.1%    0.8%    0.8%    0.6%    0.6%
2015-06-15   69,757     100.0%  3.3%    1.6%    1.3%    1.0%    0.9%    0.7%    0.7%    0.6%
2015-06-22   68,400     100.0%  3.4%    1.7%    1.2%    1.0%    0.8%    0.7%    0.6%    0.6%
2015-06-29   68,147     100.0%  3.4%    1.7%    1.3%    0.9%    0.8%    0.7%    0.6%    0.5%
2015-07-06   83,944     100.0%  2.8%    1.5%    0.9%    0.7%    0.6%    0.5%    0.5%    0.4%
2015-07-13   80,563     100.0%  3.0%    1.3%    0.9%    0.7%    0.6%    0.6%    0.5%    0.5%
2015-07-20   88,261     100.0%  3.2%    1.2%    0.9%    0.7%    0.6%    0.5%    0.6%    0.3%
2015-07-27   73,190     100.0%  2.6%    1.2%    1.0%    0.8%    0.7%    0.6%    0.3%
2015-08-03   67,081     100.0%  2.7%    1.3%    0.9%    0.8%    0.8%    0.4%
2015-08-10   64,291     100.0%  3.0%    1.4%    0.8%    0.9%    0.4%
2015-08-17   65,264     100.0%  3.0%    1.4%    1.1%    0.5%
2015-08-24   65,333     100.0%  2.8%    1.4%    0.6%
2015-08-31   62,329     100.0%  3.1%    0.9%
2015-09-07   71,205     100.0%  2.2%
2015-09-14   32,941     100.0%
All cohorts  1,407,580  100.0%  3.3%    1.6%    1.2%    0.9%    0.8%    0.7%    0.7%    0.6%
```

### Active users (last 7 days of the data)

```
Average DAU 11,867, WAU 79,005, MAU 304,648; stickiness (DAU/MAU) 3.9% over days with a full 28-day window.

Day         DAU     WAU (7 d)  MAU (28 d)  DAU/MAU
----------  ------  ---------  ----------  -------
2015-09-12  9,944   79,654     286,102     3.5%
2015-09-13  10,768  81,028     287,442     3.7%
2015-09-14  13,389  82,067     288,057     4.6%
2015-09-15  12,687  81,945     287,982     4.4%
2015-09-16  6,824   76,257     283,171     2.4%
2015-09-17  6,270   69,052     278,582     2.3%
2015-09-18  1,016   57,878     269,694     0.4%
```

### Metric tree for transactions

```
Total 'transaction' events: 22,457
  |--   Active users: 1,407,580
  |-- x Share who did 'transaction': 0.83%
  `-- x 'transaction' events per converting user: 1.92

Change between the two halves of the range:
Factor                                    First half  Second half  Change  Share of the move
----------------------------------------  ----------  -----------  ------  -----------------
Active users                              712,466     729,247      +2.4%   -48%
Share who did 'transaction'               0.86%       0.78%        -9.7%   211%
'transaction' events per converting user  1.869       1.927        +3.1%   -63%
```

**What the data says.** Almost all visitors only browse: 2.35% of viewers ever add to cart and 0.71% ever buy, but 30.2% of those who add to cart go on to buy. Retention is very low: 3.26% of new visitors are seen again the following week, and stickiness (DAU/MAU) is 3.9%. This is a shop people visit once, so the biggest lever in the tree is the share of visitors who convert, not how often they return. The last day in the file is incomplete, which is why its DAU is so low.

## 3. UC Berkeley admissions, 1973: Simpson's paradox on real numbers

**Source.** `https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/datasets/UCBAdmissions.csv`, the `UCBAdmissions` table that ships with R (aggregate admissions for the six largest departments; public aggregate data, 24 rows).

Treat men as group A and women as group B, with 'admitted' as the conversion:

| Department | Men applied | Men admitted | Women applied | Women admitted |
|---|---|---|---|---|
| A | 825 | 62.1% | 108 | 82.4% |
| B | 560 | 63.0% | 25 | 68.0% |
| C | 325 | 36.9% | 593 | 34.1% |
| D | 417 | 33.1% | 375 | 34.9% |
| E | 191 | 27.7% | 393 | 23.9% |
| F | 373 | 5.9% | 341 | 7.0% |
| **All six** | 2,691 | **44.5%** | 1,835 | **30.4%** |

Overall, women were admitted 14.2 percentage points less often than men (p = 7.8e-22). But women had the higher admission rate in 4 of the 6 departments, and after re-weighting each department by its size the difference is +4.3 points in favour of women. `simpson_check` reports `mix_shift = True`: the overall gap comes from *where* people applied (women applied more to departments that reject most applicants), not from how each department treated them. In an A/B test the same thing happens when the two groups contain different mixes of platforms or countries.

