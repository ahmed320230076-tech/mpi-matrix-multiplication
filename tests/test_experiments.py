"""The experiments: the arithmetic, the commands, the order of the launches, the tables and
the figures, mostly on numbers made up here."""

import json
import os
import shutil
from itertools import groupby
from pathlib import Path
from types import SimpleNamespace

import pytest

import numpy_product
import plots
import report
import run
from outputs import RESULTS, ROOT, read_csv, write_csv

BUILD = Path(os.environ.get("MATMUL_BUILD", ROOT / "build"))


# ---- the arithmetic


def scaling_row(split="rows", prepare="each", p=4, **values):
    row = {"split": split, "kernel": "packed", "prepare": prepare, "rows": "64", "processes": p}
    row |= {"seconds": 0.5, "mean_prepare": 0.05, "mean_multiply": 0.3, "max_compute": 0.4}
    return {key: str(value) for key, value in (row | values).items()}


def test_the_five_parts_of_a_run():
    # One process needs 1.0 s, 0.04 s of it for preparing. Four processes need 0.5 s.
    share, again, slower, waiting, moving = report.parts(scaling_row(), 1.0, 0.04)
    assert share == 0.25
    assert again == pytest.approx(0.05 - 0.01)
    assert slower == pytest.approx(0.3 - 0.24)
    assert waiting == pytest.approx(0.4 - 0.35)
    assert moving == pytest.approx(0.1)
    assert share + again + slower + waiting + moving == pytest.approx(0.5, abs=1e-12)


def test_the_parts_are_means_over_the_launches():
    rows = [scaling_row(seconds=s) for s in (0.5, 0.6, 1.0)]
    assert report.mean_parts(rows, 1.0, 0.04)[4] == pytest.approx(0.3)  # not the median, 0.2


def test_median_and_range():
    assert report.spread([0.5, 0.25, 4.0]) == "0.5 (0.25 to 4)"
    assert report.spread([1234.4, 1234.4, 1234.4]) == "1234 (1234 to 1234)"


def test_faster_only_if_the_ranges_do_not_overlap():
    assert report.faster([1.0, 1.1], [1.2, 1.3])
    assert not report.faster([1.0, 1.25], [1.2, 1.3])
    assert not report.faster([1.2, 1.3], [1.0, 1.1])
    assert not report.faster([1.0, 1.2], [1.2, 1.3])  # ranges that only touch


def test_from_which_size_on():
    wins = {32: False, 64: True, 128: False, 256: True, 512: True}
    assert report.break_even(list(wins), wins) == 256  # not 64, where it did not last
    assert report.break_even(list(wins), wins | {512: False}) is None
    assert report.break_even(list(wins), dict.fromkeys(wins, True)) == 32


def busy_rows(kind, speeds):
    """speeds: {(processes, launch): [GFLOP/s of each rank]}."""
    return [
        {"kind": kind, "launch": str(n), "size": "2048", "processes": str(p), "gflops": str(speed)}
        for (p, n), mine in speeds.items()
        for speed in mine
    ]


def test_the_ceiling():
    speeds = {(1, 1): [10], (1, 2): [20], (1, 3): [40], (2, 1): [10, 20], (2, 2): [15, 25]}
    each, total, ceiling = report.ceilings(busy_rows("busy", speeds), "busy")[2]
    assert each == [15, 20]
    assert total == [30, 40]
    assert ceiling == [1.5, 2.0]  # over the median of one process alone, 20


def test_the_bytes_formulas():
    n = 36
    assert report.formula("rows", 4, n) == 8 * n * n * 3 * 1.5
    assert report.formula("summa", 9, n) == pytest.approx(8 * n * n * (8 / 3 + 4))
    assert report.formula("cannon", 9, n) == pytest.approx(8 * n * n * (8 / 3 + 4 + 4 / 3))
    assert report.formula("rows", 1, n) == report.formula("cannon", 1, n) == 0


# ---- the commands, the order and the repeats


def test_the_command_lines(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "THREADS", 8)
    job = run.Job("matmul", 2048, 8, "demand", prepare="once")
    words = run.command(job, tmp_path, 5)
    start = "mpirun --use-hwthread-cpus --bind-to none --mca osc ^ucx -n 8".split()
    assert words[: len(start)] == start
    assert words[len(start)] == str(tmp_path / "matmul")
    assert (
        words[len(start) + 1 :]
        == (
            "--split demand --kernel packed --size 2048 --warmup 1 --check --prepare once "
            "--repeat 5 --csv"
        ).split()
    )
    many = run.command(run.Job("matmul", 360, 9, "summa"), tmp_path, 3)
    assert "--oversubscribe" in many and "--use-hwthread-cpus" not in many
    assert "--prepare" not in many
    busy = run.command(run.Job("probe", 2048, 2, "busy"), tmp_path, 3)
    assert busy[-7:] == [
        str(tmp_path / "probe"), "busy", "--size", "2048", "--repeat", "3", "--csv",
    ]  # fmt: skip
    cached = run.command(run.Job("probe", 128, 2, "cached"), tmp_path, 3)
    assert cached[-5:] == [str(tmp_path / "probe"), "cached", "--repeat", "3", "--csv"]
    monkeypatch.setattr(run, "THREADS", 2)  # a smaller computer
    assert "--oversubscribe" in run.command(job, tmp_path, 5)


def test_numpy_gets_its_threads():
    job = run.Job("numpy", 64, kernel="numpy", threads=3)
    assert run.command(job, "unused", 7)[1].endswith("numpy_product.py")
    assert run.environment(job)["OPENBLAS_NUM_THREADS"] == "3"


def test_numpy_product_prints_what_run_reads(capsys):
    assert numpy_product.main(["--size", "20", "--repeat", "3"]) == 0
    job = run.Job("numpy", 20, kernel="numpy")
    (line,) = run.median_repeat(job, capsys.readouterr().out, 3)
    assert line["check"] == "ok" and line["rows"] == "20" and float(line["seconds"]) > 0


def test_the_jobs_of_the_experiments():
    scaling = run.scaling(False)
    chosen = {(job.split, job.prepare, job.processes) for job in scaling}
    assert len(chosen) == len(scaling) == 1 + 3 * 8 + 7 + 1
    assert {("rows", "each", 8), ("rows", "once", 1), ("demand", "once", 5)} <= chosen
    assert {("summa", "-", 2), ("cannon", "-", 4), ("serial", "-", 1)} <= chosen
    assert all(job.size == 2048 for job in scaling)
    kernels = run.kernels(False)
    assert {(j.kernel, j.processes) for j in kernels if j.split == "rows"} == {
        (kernel, p) for kernel in run.KERNELS for p in (4, 8)
    }
    assert {j.size for j in kernels if j.kernel == "numpy"} == {1024, 2048}
    assert len(run.busy(False)) == 16
    assert len(run.sizes(False)) == 4 * 12
    assert sorted({j.processes for j in run.bytes_moved(False)}) == [1, 4, 9, 16, 25, 36]
    near = run.near_1024(False)
    assert {(j.size, j.kernel) for j in near} == {
        (size, kernel) for size in (1000, 1023, 1024, 1025) for kernel in run.KERNELS
    }
    assert len(near) == 12 and {(j.split, j.processes) for j in near} == {("serial", 1)}
    assert {run.repeats(j) for j in near} == {5}


def test_the_launches_are_in_one_random_order():
    jobs = [run.Job("matmul", n) for n in range(1, 21)]
    plan = run.schedule(jobs, 5)
    assert len(plan) == len(set(plan)) == 100
    assert plan == run.schedule(jobs, 5)  # the seed is fixed
    assert plan != sorted(plan, key=lambda item: (item[0].size, item[1]))
    assert len(list(groupby(job for job, _ in plan))) > 50  # not job by job
    assert len(list(groupby(number for _, number in plan))) > 50  # not launch by launch


def test_enough_repeats_and_an_odd_number_of_them():
    for n in run.SIZES:
        count = run.repeats(run.Job("matmul", n))
        assert count >= 3 and count % 2 == 1
        assert count * max(2 * n**3 / run.RATE["packed"], run.SHORTEST) >= run.WORK
    assert run.repeats(run.Job("matmul", 2048)) == 3
    assert run.repeats(run.Job("matmul", 360, timed=False)) == 3
    assert run.repeats(run.Job("probe", 2048, 8, "busy")) == 3


def matmul_output(seconds, check="ok"):
    lines = [f"{i},{s},{check}" for i, s in enumerate(seconds, 1)]
    return "\n".join(["repeat,seconds,check", *lines]) + "\n"


def test_the_repeat_with_the_median_time_counts():
    job = run.Job("matmul", 8)
    (line,) = run.median_repeat(job, matmul_output([0.9, 0.1, 0.5]), 3)
    assert line["repeat"] == "3"  # neither the best nor the first
    with pytest.raises(run.RunFailed):
        run.median_repeat(job, matmul_output([0.9, 0.1]), 3)
    with pytest.raises(run.RunFailed):
        run.median_repeat(job, matmul_output([0.9, 0.1, 0.5], check="-"), 3)


def test_the_median_repeat_of_probe():
    job = run.Job("probe", 8, 2, "busy")
    speeds = {1: (50, 50), 2: (10, 20), 3: (30, 35)}  # sums 100, 30, 65
    lines = [f"{repeat},{rank},{s[rank]}" for rank in (0, 1) for repeat, s in speeds.items()]
    out = run.median_repeat(job, "\n".join(["repeat,rank,gflops", *lines]), 3)
    assert [(line["repeat"], line["gflops"]) for line in out] == [("3", "30"), ("3", "35")]


def test_a_full_run_launches_every_job_five_times(monkeypatch, tmp_path):
    for name in ("matmul", "probe"):
        (tmp_path / name).write_text("")
    started, pauses = [], []

    def fake(words, env):
        """A program that needs as many seconds as this is its launch."""
        started.append(tuple(words))
        count = int(words[words.index("--repeat") + 1])
        number = started.count(tuple(words))
        lines = [f"{i},{number}.{i},ok" for i in range(1, count + 1)]
        return "\n".join(["repeat,seconds,check", *lines])

    monkeypatch.setattr(run, "setup", lambda build: {})
    monkeypatch.setattr(run, "launch", fake)
    monkeypatch.setattr(run.time, "sleep", pauses.append)
    out = tmp_path / "out"
    arguments = ["--only", "scaling", "sizes", "--out", str(out), "--build", str(tmp_path)]
    assert run.main(arguments) == 0
    jobs = set(run.scaling(False)) | set(run.sizes(False))
    assert len(jobs) < len(run.scaling(False)) + len(run.sizes(False))  # some are shared
    assert len(started) == 5 * len(jobs) and pauses == [1.0] * len(started)
    assert {started.count(words) for words in started} == {5}
    rows = read_csv(out, "scaling")
    assert len(rows) == 5 * len(run.scaling(False))
    assert [row["launch"] for row in rows[:5]] == ["1", "2", "3", "4", "5"]
    # every line is the median of its launch: the serial job has 3 repeats, the middle is .2
    assert sorted(row["seconds"] for row in rows[:5]) == ["1.2", "2.2", "3.2", "4.2", "5.2"]


def test_a_failing_run_stops_with_a_message(monkeypatch, tmp_path, capsys):
    for name in ("matmul", "probe"):
        (tmp_path / name).write_text("")
    failed = SimpleNamespace(returncode=3, stdout="", stderr="it broke\n")
    monkeypatch.setattr(run, "setup", lambda build: {})
    monkeypatch.setattr(run.subprocess, "run", lambda *a, **k: failed)
    out = tmp_path / "out"
    assert run.main(["--quick", "--out", str(out), "--build", str(tmp_path)]) == 1
    said = capsys.readouterr().err
    assert "a run failed" in said and "it broke" in said and "exit code 3" in said
    assert not out.exists()


def test_quick_never_replaces_the_real_results():
    for arguments in (["--quick"], ["--quick", "--out", str(RESULTS)]):
        with pytest.raises(SystemExit):
            run.main(arguments)


# ---- tables and figures from made-up files


def matmul_line(launch, split, prepare, p, rows, seconds, kernel="packed", moved=0):
    return {
        "launch": launch, "repeats": 3, "threads": 1, "split": split, "kernel": kernel,
        "prepare": prepare, "rows": rows, "inner": rows, "cols": rows, "processes": p,
        "grid": "-", "repeat": 1, "seconds": seconds, "mean_prepare": 0.01,
        "mean_multiply": seconds / 2, "max_compute": seconds * 0.8, "bytes": moved,
        "check": "ok",
    }  # fmt: skip


SPLIT_SECONDS = {("rows", "each"): 0.6, ("rows", "once"): 0.5, ("demand", "once"): 0.4}


def made_up(folder):
    """A results folder with made-up numbers: one process needs 1 s, launch n is n % slower."""
    folder.mkdir()
    launches = (1, 2, 3)
    kernels, scaling, busy, sizes, moved, near = [], [], [], [], [], []
    for n in launches:
        slow = 1 + n / 100
        kernels += [matmul_line(n, "serial", "-", 1, 64, 0.02 * slow, k) for k in run.KERNELS]
        kernels += [matmul_line(n, "rows", "once", 4, 64, 0.01 * slow, k) for k in run.KERNELS]
        scaling.append(matmul_line(n, "serial", "-", 1, 64, slow))
        scaling.append(matmul_line(n, "summa", "-", 4, 64, 0.7 * slow))
        for (split, prepare), seconds in SPLIT_SECONDS.items():
            for p in (1, 4):
                time = slow if p == 1 else seconds * slow
                scaling.append(matmul_line(n, split, prepare, p, 64, time))
        for kind, speed in (("busy", 30), ("cached", 40)):
            for p in (1, 2, 4):
                busy += [
                    {"launch": n, "repeats": 3, "size": 64, "kind": kind, "processes": p,
                     "rank": rank, "repeat": 1, "gflops": speed + n}
                    for rank in range(p)
                ]  # fmt: skip
        for size, textbook in ((1023, 2), (1024, 4)):
            for kernel, seconds in zip(run.KERNELS, (textbook, 1, 0.5)):
                near.append(matmul_line(n, "serial", "-", 1, size, seconds * slow, kernel))
        for size in (32, 64, 128):
            sizes.append(matmul_line(n, "serial", "-", 1, size, 0.010 * slow))
            for split in ("rows", "demand", "summa"):
                pays = size >= (128 if split == "summa" else 64)
                time = (0.005 if pays else 0.020) * slow
                sizes.append(matmul_line(n, split, "-", 4, size, time))
        for split, prepare in (("rows", "each"), ("rows", "once"), ("summa", "-"), ("cannon", "-")):
            for p in (1, 4):
                real = "rows" if prepare == "once" else split
                value = int(report.formula(real, p, 36)) + (64 if prepare == "once" else 0)
                moved.append(matmul_line(n, split, prepare, p, 36, 0.001, moved=value))
    for name, rows in zip(
        run.EXPERIMENTS, (kernels, scaling, busy, sizes, moved, near), strict=True
    ):
        write_csv(folder / f"{name}.csv", rows)
    return folder


@pytest.fixture
def made(tmp_path):
    return made_up(tmp_path / "results")


def cells(text, *start):
    """The cells of the one table line that begins with `start`."""
    wanted = "| " + " | ".join(str(s) for s in start) + " |"
    (line,) = [line for line in text.splitlines() if line.startswith(wanted)]
    return [cell.strip() for cell in line.strip("|").split("|")]


def test_the_scaling_table(made):
    text = report.scaling_table(made)
    seconds, speedups = text.split("Speed-up")
    assert cells(seconds, 4)[1:] == [
        "0.612 (0.606 to 0.618)",
        "0.51 (0.505 to 0.515)",
        "0.408 (0.404 to 0.412)",
        "0.714 (0.707 to 0.721)",
        "-",
    ]
    assert cells(speedups, 4)[2] == "2 (1.98 to 2.02)"  # 1.02 s over 0.51 s
    assert cells(speedups, 4)[-1] == "4"
    assert "4 processes: the smallest median is that of demand once; it is faster than" in text
    assert "rows once is faster than rows each with 4 processes." in text


def test_overlapping_ranges_are_not_called_faster(made):
    rows = read_csv(made, "scaling")
    for row in rows:
        if row["split"] == "demand" and row["processes"] == "4" and row["launch"] == "3":
            row["seconds"] = "0.9"
    write_csv(made / "scaling.csv", rows)
    text = report.scaling_table(made)
    assert "of demand once; its range overlaps that of rows each, rows once and summa." in text


def test_the_time_of_one_process_is_a_median(made):
    rows = read_csv(made, "scaling")
    for row in rows:
        if row["split"] == "serial":
            row["seconds"] = {"1": "1", "2": "2", "3": "6"}[row["launch"]]
            row["mean_prepare"] = {"1": "0.01", "2": "0.02", "3": "0.09"}[row["launch"]]
    write_csv(made / "scaling.csv", rows)
    scaling = report.Scaling(made)
    assert (scaling.t1, scaling.p1) == (2.0, 0.02)


def test_the_table_beside_1024(made):
    text = report.near_table(made)
    assert cells(text, 1024)[1:] == [
        "4.08 (4.04 to 4.12)",
        "1.02 (1.01 to 1.03)",
        "0.51 (0.505 to 0.515)",
        "8",
    ]
    assert cells(text, 1023)[-1] == "4"


def test_the_summary_has_the_sizes_beside_1024_once_they_are_measured(made):
    arguments = ["--results", str(made)]
    assert report.main(arguments) == 0
    assert "1024 a special size" in (made / "summary.md").read_text(encoding="utf-8")
    (made / "near_1024.csv").unlink()
    assert report.main(arguments) == 0
    assert "1024 a special size" not in (made / "summary.md").read_text(encoding="utf-8")


def test_the_parts_table(made):
    text = report.parts_table(made)
    values = [float(v) for v in cells(text, "demand once", 4)[2:]]
    assert values[0] == pytest.approx(1.02 / 4, abs=1e-3)
    assert values[-1] == pytest.approx(0.408, abs=1e-3)
    assert sum(values[:-1]) == pytest.approx(values[-1], abs=3e-3)
    assert "summa" not in report.parts_table(made, short=True)


def test_the_other_tables(made):
    kernels = report.kernels_table(made)
    assert cells(kernels, 64, "ordered", "-")[4] == "0.0204 (0.0202 to 0.0206)"
    assert cells(kernels, 64, "ordered", "rows")[4] == "0.0102 (0.0101 to 0.0103)"
    ceiling = report.ceiling_table(made)
    assert cells(ceiling, 4)[1:4] == ["32 (31 to 33)", "128 (124 to 132)", "4"]
    assert cells(ceiling, 4)[4] == "42 (41 to 43)"
    sizes = report.sizes_table(made)
    assert cells(sizes, 32)[1:3] == ["10.2 (10.1 to 10.3)", "20.4 (20.2 to 20.6)"]
    assert "- rows: faster than one process from size 64 on." in sizes
    assert "- summa: faster than one process from size 128 on." in sizes
    moved = report.bytes_table(made)
    assert cells(moved, "rows each", 4)[2:] == ["46656", "46656", "4.5000", "4.5000"]
    assert cells(moved, "rows once", 4)[2:4] == ["46720", "-"]
    assert cells(report.bytes_table(made, short=True), 4)[1] == "4.5000 (4.5000)"


@pytest.mark.parametrize(
    "name, column, block",
    [
        ("kernels", "seconds", "kernels"),
        ("scaling", "seconds", "scaling"),
        ("scaling", "mean_prepare", "parts"),
        ("bytes", "bytes", "bytes"),
    ],
)
def test_a_changed_file_changes_its_block_of_the_readme(made, tmp_path, name, column, block):
    readme = tmp_path / "README.md"
    readme.write_text(f"a\n<!-- table:{block} -->\nold\n<!-- /table -->\nz\n", encoding="utf-8")
    arguments = ["--results", str(made), "--readme", str(readme)]
    assert report.main(arguments) == 0
    before = readme.read_text(encoding="utf-8")
    assert before.startswith("a\n<!-- table:") and before.endswith("<!-- /table -->\nz\n")
    assert "old" not in before
    rows = read_csv(made, name)
    for row in rows:
        if row["processes"] == "4":
            row[column] = str(2 * float(row[column])) if column != "bytes" else "999936"
    write_csv(made / f"{name}.csv", rows)
    assert report.main(arguments) == 0
    assert readme.read_text(encoding="utf-8") != before


def test_the_readme_has_the_four_blocks():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    found = [match.group(2) for match in report.BLOCK.finditer(text)]
    assert sorted(found) == sorted(report.IN_README)  # each one once, in any order


def test_a_missing_file_is_named(made, capsys):
    (made / "busy.csv").unlink()
    assert report.main(["--results", str(made)]) == 1
    assert "busy.csv is missing: run python experiments/run.py --only busy" in (
        capsys.readouterr().err
    )
    assert plots.main(["--results", str(made)]) == 1
    assert "busy.csv is missing" in capsys.readouterr().err
    assert not (made / "summary.md").exists()


@pytest.mark.parametrize(
    "name, figure", [("scaling", "time_split"), ("busy", "speedup"), ("sizes", "sizes")]
)
def test_the_figures_follow_the_files(made, name, figure):
    arguments = ["--results", str(made)]
    assert plots.main(arguments) == 0
    path = made / "figures" / f"{figure}.png"
    before = path.read_bytes()
    assert plots.main(arguments) == 0
    assert path.read_bytes() == before and len(before) < 100_000
    assert (made / "figures" / "splits.png").stat().st_size < 100_000
    rows = read_csv(made, name)
    for row in rows:
        if row["processes"] != "1":
            column = "gflops" if name == "busy" else "seconds"
            row[column] = str(0.8 * float(row[column]))
    write_csv(made / f"{name}.csv", rows)
    assert plots.main(arguments) == 0
    assert path.read_bytes() != before


@pytest.mark.parametrize(
    "split, prepare, shown", [("rows", "each", True), ("demand", "once", True), ("rows", "once", 0)]
)
def test_the_time_split_shows_rows_each_and_demand_once(made, split, prepare, shown):
    assert plots.main(["--results", str(made)]) == 0
    path = made / "figures" / "time_split.png"
    before = path.read_bytes()
    rows = read_csv(made, "scaling")
    for row in rows:
        if (row["split"], row["prepare"], row["processes"]) == (split, prepare, "4"):
            row["mean_prepare"] = "0.09"
    write_csv(made / "scaling.csv", rows)
    assert plots.main(["--results", str(made)]) == 0
    assert (path.read_bytes() != before) == bool(shown)


def test_labels_are_kept_apart():
    assert plots.apart([3.0, 1.0, 1.05, 1.1], 0.5) == [3.0, 1.0, 1.5, 2.0]


@pytest.mark.parametrize("split", ["rows", "demand", "summa", "cannon"])
@pytest.mark.parametrize("matrix", "abc")
def test_the_picture_of_the_splits_covers_each_matrix_once(split, matrix):
    held = plots.holders(split, matrix)
    assert sum(width * height for _, _, width, height, _ in held) == 1
    owners = [process for *_, process in held]
    assert owners in ([None], [0]) or sorted(owners) == [0, 1, 2, 3]


def test_cannon_starts_with_blocks_that_fit_together():
    def part_of(matrix, axis):
        return {p: int(2 * (x, y)[axis]) for x, y, _, _, p in plots.holders("cannon", matrix)}

    for process in range(4):
        row, col = process // 2, process % 2
        k = (row + col) % 2
        assert (part_of("a", 1)[process], part_of("a", 0)[process]) == (row, k)
        assert (part_of("b", 1)[process], part_of("b", 0)[process]) == (k, col)


# ---- the saved results, and the whole chain on tiny sizes


@pytest.mark.skipif(not (RESULTS / "summary.md").is_file(), reason="no results yet")
def test_the_saved_summary_is_the_report_of_the_saved_files(tmp_path):
    copy = tmp_path / "results"
    shutil.copytree(RESULTS, copy)
    assert report.main(["--results", str(copy)]) == 0
    assert (copy / "summary.md").read_bytes() == (RESULTS / "summary.md").read_bytes()


@pytest.mark.skipif(not (RESULTS / "setup.json").is_file(), reason="no results yet")
def test_the_setup_names_no_computer_and_no_path():
    text = (RESULTS / "setup.json").read_text(encoding="utf-8")
    assert "/home" not in text and "/mnt" not in text and "Users" not in text
    assert set(json.loads(text)) >= {"cpu", "compiler", "flags", "open_mpi", "numpy", "kernel"}


@pytest.mark.skipif(not (BUILD / "matmul").is_file(), reason="matmul is not built")
def test_the_whole_chain_on_tiny_sizes(tmp_path):
    out = tmp_path / "quick"
    assert run.main(["--quick", "--out", str(out), "--build", str(BUILD)]) == 0
    assert report.main(["--results", str(out)]) == 0
    assert plots.main(["--results", str(out)]) == 0
    assert (out / "setup.json").is_file()
    for name in run.EXPERIMENTS:
        assert b"\r" not in (out / f"{name}.csv").read_bytes()
    # the options reach the programs
    scaling = read_csv(out, "scaling")
    ran = {(r["split"], r["prepare"], r["processes"]) for r in scaling}
    assert {("rows", "each", "4"), ("rows", "once", "4"), ("demand", "once", "2")} <= ran
    assert {r["rows"] for r in scaling} == {"96"}
    threads = {r["threads"] for r in read_csv(out, "kernels") if r["kernel"] == "numpy"}
    assert len(threads) == 2
    assert {r["kind"] for r in read_csv(out, "busy")} == {"busy", "cached"}
