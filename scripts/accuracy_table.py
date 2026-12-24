"""Publish how closely abkit agrees with SciPy and statsmodels.

Reads tests/fixtures/reference.json (made once by make_reference_fixtures.py),
recomputes every value with abkit, and writes docs/ACCURACY.md. SciPy is not
needed to run this script.

    python scripts/accuracy_table.py
"""

from __future__ import annotations

import json
import platform
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from abkit import accuracy  # noqa: E402


def sci(x: float) -> str:
    return "0 (identical)" if x == 0 else f"{x:.1e}"


def main() -> None:
    ref = json.loads((ROOT / "tests" / "fixtures" / "reference.json").read_text(encoding="utf-8"))
    rows = accuracy.compare(ref)
    v = ref["versions"]
    total = sum(r.count for r in rows)
    worst_rel = max(
        r.max_rel for r in rows if r.quantity != "sample size" or "averages" not in r.group
    )
    lines = [
        "# Accuracy against SciPy and statsmodels",
        "",
        f"Recorded {date.today().isoformat()} with Python {platform.python_version()} on "
        f"{platform.system()} {platform.machine()}. Reference values: SciPy {v['scipy']}, "
        f"statsmodels {v['statsmodels']}, NumPy {v['numpy']} (computed once with Python "
        f"{v['python']} and saved in `tests/fixtures/reference.json`). Reproduce with "
        "`python scripts/accuracy_table.py`.",
        "",
        f"**{total:,} reference values compared.** 'Largest relative difference' is "
        "|abkit - reference| / |reference|, the strict measure: a p-value of 1e-200 has to be "
        "right in its leading digits, not just close to zero. 'Digits' is how many significant "
        "digits agree in the worst case.",
        "",
        "| Area | Quantity | Reference function | Values | Largest absolute difference | Largest relative difference | Digits |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r.group} | {r.quantity} | `{r.reference}` | {r.count:,} | {sci(r.max_abs)} "
            f"| {sci(r.max_rel)} | {accuracy.digits(r.max_rel)} |"
        )
    lines += [
        "",
        "## What was compared",
        "",
        "- **Normal:** 761 points from -38 to 38 (p-values down to 1e-300) and 1,017 "
        "probabilities from 1e-300 to 0.9995 for the inverse.",
        "- **Student's t:** 24 degrees of freedom from 1 to 1,000,000 (including fractional "
        "ones, as Welch's test produces), 305 t values from -40 to 40, 28 probabilities from "
        "1e-15 to 0.999 for the inverse.",
        "- **Chi-square:** 21 degrees of freedom from 0.5 to 10,000, 37 points each, the same "
        "28 probabilities for the inverse.",
        "- **Tests:** about 300 random cases each for the two-proportion z-test, Welch's "
        "t-test (bell-shaped, skewed and mostly-zero data) and the SRM chi-square test; 150 "
        "p-value lists for the corrections; 400 cases each for the two power calculators.",
        "- **Ratio metric and CUPED** have no ready-made function in SciPy, so they are checked "
        "against an independent method that must give the same answer: the delta-method "
        "variance against a cluster-robust regression (clusters = users), and CUPED against "
        "the treatment coefficient of the regression `y ~ treatment + pre-period value`.",
        "",
        "## Where the agreement is weakest, and why",
        "",
        "- **Student's t with very large degrees of freedom** (around a million) agrees to "
        "about 10 significant digits instead of 13. The incomplete beta function is evaluated "
        "at a point extremely close to 1 there, and ordinary double precision cannot hold that "
        "point exactly. A p-value of 0.0438870669 versus 0.0438870670 changes no decision.",
        "- **Sample size for averages** differs from statsmodels in the fifth significant "
        "digit (a few users in a hundred thousand). statsmodels solves the power equation "
        "numerically and includes the tiny chance of a significant result in the wrong "
        "direction; abkit uses the textbook closed form, which leaves it out.",
        "- **The sequential test (mSPRT) and the bootstrap** have no reference implementation "
        "in SciPy or statsmodels. The mSPRT is tested against the paper's formulas typed out "
        "literally and by simulation; the bootstrap by simulation and against Welch's interval. "
        "See [SIMULATIONS.md](SIMULATIONS.md).",
        "",
        f"Excluding the sample-size row explained above, the worst relative difference "
        f"anywhere is {worst_rel:.1e}.",
        "",
    ]
    (ROOT / "docs" / "ACCURACY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:14] + lines[14 : 14 + len(rows)]))


if __name__ == "__main__":
    main()
