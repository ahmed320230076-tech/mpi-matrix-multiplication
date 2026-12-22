"""Where the results are, and reading and writing them."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


class MissingResults(Exception):
    """A file or a line that a table or a figure needs is not there."""


def read_csv(folder, name):
    path = Path(folder) / f"{name}.csv"
    if not path.is_file():
        raise MissingResults(f"{path.name} is missing: run python experiments/run.py --only {name}")
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise MissingResults(f"{path.name} is empty: run python experiments/run.py --only {name}")
    return rows


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
