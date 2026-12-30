"""Every number in the text of the README, worked out again from results/*.csv.

This file reads the CSV files with its own code, so that a mistake in report.py cannot hide here.
"""

import csv
import re
from statistics import mean, median

import pytest

import report
from outputs import RESULTS, ROOT

README = (ROOT / "README.md").read_text(encoding="utf-8")


def rows(name, **wanted):
    with (RESULTS / f"{name}.csv").open(encoding="utf-8", newline="") as file:
        return [
            row
            for row in csv.DictReader(file)
            if all(row[column] == str(value) for column, value in wanted.items())
        ]


def middle(name, column="seconds", **wanted):
    """Median over the five launches of one job."""
    values = [float(row[column]) for row in rows(name, **wanted)]
    assert len(values) == 5, wanted
    return median(values)


def kernel(name, processes=1):
    split = "serial" if processes == 1 else "rows"
    return middle("kernels", kernel=name, split=split, processes=processes, rows=1024)


def numpy(threads):
    return middle("kernels", kernel="numpy", threads=threads, rows=1024)


def near_1024(name, size):
    return middle("near_1024", kernel=name, rows=size)


def best_speedup():
    one = middle("scaling", split="serial")
    jobs = {(row["split"], row["prepare"], row["processes"]) for row in rows("scaling")}
    return max(one / middle("scaling", split=s, prepare=o, processes=p) for s, o, p in jobs)


def rows_on_eight():
    """Total, perfect share, slower cores, prepared again, moving data, waiting."""
    runs = rows("scaling", split="rows", prepare="each", processes=8)
    total, prepare, multiply, largest = (
        mean(float(row[column]) for row in runs)
        for column in ("seconds", "mean_prepare", "mean_multiply", "max_compute")
    )
    one = middle("scaling", split="serial")
    one_prepare = middle("scaling", "mean_prepare", split="serial")
    return (
        total,
        one / 8,
        multiply - (one - one_prepare) / 8,
        prepare - one_prepare / 8,
        total - largest,
        largest - prepare - multiply,
    )


def speed_together(kind, processes):
    """GFLOP/s of all processes together, median over the launches."""
    found = rows("busy", kind=kind, processes=processes)
    launches = {row["launch"] for row in found}
    assert len(launches) == 5
    return median(sum(float(r["gflops"]) for r in found if r["launch"] == n) for n in launches)


def ceiling(processes):
    return speed_together("busy", processes) / speed_together("busy", 1)


def moved(split, prepare):
    return int(rows("bytes", split=split, prepare=prepare, processes=36)[0]["bytes"]) / 360**2 / 8


def wide_jobs():
    """How many timed jobs have a slowest launch above 1.5 times the fastest, and all of them."""
    jobs = {}
    columns = ("split", "kernel", "prepare", "threads", "rows", "processes")
    for name in ("kernels", "scaling", "sizes", "near_1024"):
        for row in rows(name):
            # near_1024 was measured on another day, so its jobs count as jobs of their own.
            job = (name == "near_1024", *(row[column] for column in columns))
            jobs.setdefault(job, []).append(float(row["seconds"]))
    return sum(max(times) > 1.5 * min(times) for times in jobs.values()), len(jobs)


def always_faster_from(split):
    """The smallest size from which on every run on 4 processes beats every run on one."""
    prepare = "-" if split == "summa" else "once"
    first = None
    for size in sorted({int(row["rows"]) for row in rows("sizes")}, reverse=True):
        one = [float(r["seconds"]) for r in rows("sizes", split="serial", rows=size)]
        four = [float(r["seconds"]) for r in rows("sizes", split=split, prepare=prepare, rows=size)]
        if max(four) >= min(one):
            break
        first = size
    return first


# What the text says, and the numbers for its gaps.
CLAIMS = [
    (
        "one process {:.0f} times faster than the textbook loops",
        lambda: [kernel("textbook") / kernel("packed")],
    ),
    (
        "Eight processes then add a factor of {:.1f}.",
        lambda: [kernel("packed") / kernel("packed", 8)],
    ),
    (
        "still {:.0f} times slower than the good version on one",
        lambda: [kernel("textbook", 8) / kernel("packed")],
    ),
    (
        "At sizes 1000, 1023 and 1025 one process is {:.0f} to {:.0f} times faster.",
        lambda: [
            pick(near_1024("textbook", n) / near_1024("packed", n) for n in (1000, 1023, 1025))
            for pick in (min, max)
        ],
    ),
    (
        "Size 1024 takes {:.2f} s, 1023 only {:.2f} s and 1025 only {:.2f} s.",
        lambda: [near_1024("textbook", n) for n in (1024, 1023, 1025)],
    ),
    (
        "eight processes need {:.3f} s, and a perfect split would need {:.3f} s. "
        "Of the difference, {:.3f} s is cores that multiply more slowly when all are busy, "
        "{:.3f} s is every process preparing the same matrix again, "
        "{:.3f} s is moving data and {:.3f} s is waiting",
        rows_on_eight,
    ),
    (
        "gives about {:.1f} times the speed of one process (a measurement, not a law: see Limits). "
        "The best split gets {:.1f} times.",
        lambda: [max(ceiling(p) for p in range(1, 9)), best_speedup()],
    ),
    (
        "from size {} on with rows and rows on demand, and from {} on with SUMMA",
        lambda: [always_faster_from("rows"), always_faster_from("summa")],
    ),
    ("from size {} on with rows and rows on demand", lambda: [always_faster_from("demand")]),
    (
        "the row split moves {:.1f} n² numbers and SUMMA {:.1f} n²",
        lambda: [moved("rows", "each"), moved("summa", "-")],
    ),
    ("my packed version takes {:.0%} longer", lambda: [kernel("packed") / numpy(1) - 1]),
    (
        "NumPy with 8 threads is {:.1f} times faster than my program with 8 processes",
        lambda: [kernel("packed", 8) / numpy(8)],
    ),
    (
        "one process alone {:.3f} s, but {:.3f} s when eight do it",
        lambda: [
            middle("scaling", "mean_prepare", split="serial"),
            middle("scaling", "mean_prepare", split="rows", prepare="each", processes=8),
        ],
    ),
    (
        "each of them reaches only {:.0%} of the speed it has alone",
        lambda: [speed_together("cached", 4) / 4 / speed_together("cached", 1)],
    ),
    (
        "At size 32, the row split on four processes takes {:.1f} times as long as one process.",
        lambda: [middle("sizes", split="rows", rows=32) / middle("sizes", split="serial", rows=32)],
    ),
    ("In {} of the {} timed jobs the slowest launch took more than 1.5 times", wide_jobs),
    (
        "rows on demand reached {:.2f} with 2 processes, where the ceiling is {:.2f}",
        lambda: [
            middle("scaling", split="serial") / middle("scaling", split="demand", processes=2),
            ceiling(2),
        ],
    ),
]


def plain(text):
    """The text without tables and code, on one line, percentages as Python writes them."""
    text = report.BLOCK.sub("", text)
    text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    return " ".join(text.split()).replace(" %", "%")


@pytest.mark.parametrize("sentence, numbers", CLAIMS)
def test_the_text_says_what_the_files_say(sentence, numbers):
    assert sentence.format(*numbers()) in plain(README)


def test_no_measured_number_is_left_out():
    number = re.compile(r"\d+\.\d+|\d+%")
    checked = {
        found for sentence, make in CLAIMS for found in number.findall(sentence.format(*make()))
    }
    assert set(number.findall(plain(README))) <= checked


def test_demand_has_the_smallest_median_with_2_to_7_processes_and_5_make_once_faster():
    assert "smallest median time with 2 to 7 processes" in plain(README)
    assert "clearly faster only with 5 processes" in plain(README)
    apart = []
    for p in range(2, 9):
        times = {}
        for row in rows("scaling", processes=p):
            times.setdefault((row["split"], row["prepare"]), []).append(float(row["seconds"]))
        best = min(times, key=lambda job: median(times[job]))
        assert (best == ("demand", "once")) == (p < 8)
        if max(times["rows", "once"]) < min(times["rows", "each"]):
            apart.append(p)
    assert apart == [5]


def test_where_demand_is_clearly_faster():
    beaten = {}
    for p in range(2, 8):
        times = {}
        for row in rows("scaling", processes=p):
            times.setdefault((row["split"], row["prepare"]), []).append(float(row["seconds"]))
        demand = times.pop(("demand", "once"))
        slower = [job for job, other in times.items() if max(demand) < min(other)]
        if slower:
            beaten[p] = sorted(slower)
    assert beaten == {3: [("rows", "each")], 5: [("rows", "each"), ("summa", "-")]}
    assert (
        "with 3 processes it beats rows each, with 5 rows each and SUMMA. "
        "In every other comparison the ranges overlap."
    ) in plain(README)


def test_every_product_was_checked():
    for name in ("scaling", "sizes", "bytes", "kernels", "near_1024"):
        assert {row["check"] for row in rows(name)} == {"ok"}


def test_the_tables_are_up_to_date():
    assert report.fill_readme(README, report.readme_tables(RESULTS)) == README
    tables = report.summary_tables(RESULTS)
    assert (RESULTS / "summary.md").read_text(encoding="utf-8") == report.summary(tables)


def linked_file(target):
    """What a link of the README leads to. The badge leads to a page on GitHub, made from a file."""
    name = target.removeprefix("../../actions/workflows/").removesuffix("/badge.svg")
    return ROOT / (target if name == target else f".github/workflows/{name}")


def test_the_files_the_readme_points_to_exist():
    for link in re.findall(r"\]\(([^)#]+)\)", README):
        assert linked_file(link).is_file(), link
