import csv
import json
from pathlib import Path

import pytest

from abkit import simulate

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def reference() -> dict:
    """SciPy/statsmodels values saved by scripts/make_reference_fixtures.py."""
    return json.loads((FIXTURES / "reference.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def sim_log(tmp_path_factory) -> str:
    """A synthetic log with a true +30% lift in the purchase rate."""
    path = tmp_path_factory.mktemp("sim") / "log.csv"
    simulate.write_csv(simulate.SimConfig(users=6000, lift=0.30, seed=3), str(path))
    return str(path)


@pytest.fixture(scope="session")
def aa_log(tmp_path_factory) -> str:
    """A synthetic log with no true difference."""
    path = tmp_path_factory.mktemp("aa") / "log.csv"
    simulate.write_csv(simulate.SimConfig(users=3000, lift=0.0, seed=5), str(path))
    return str(path)


@pytest.fixture
def write_log(tmp_path):
    """Write rows (user, timestamp, event, variant, value, segment) as a CSV."""

    def _write(rows, name="log.csv", header=simulate.HEADER, newline="\n", encoding="utf-8"):
        path = tmp_path / name
        with open(path, "w", encoding=encoding, newline="") as fh:
            writer = csv.writer(fh, lineterminator=newline)
            writer.writerow(header)
            writer.writerows(rows)
        return str(path)

    return _write
