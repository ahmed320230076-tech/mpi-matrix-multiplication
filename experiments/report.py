"""Turn the CSV files into tables: results/summary.md and the table blocks of the README.

python experiments/report.py [--results DIR] [--readme FILE]
A block "<!-- table:NAME --> ... <!-- /table -->" gets the table of that name.
"""

import argparse
import re
import sys
from pathlib import Path
from statistics import fmean, median

from outputs import RESULTS, ROOT, MissingResults, read_csv

BLOCK = re.compile(r"(<!-- table:([\w-]+) -->\n).*?(<!-- /table -->)", re.DOTALL)
# (split, prepare) as in the files, in the order of the columns.
SPLITS = (("rows", "each"), ("rows", "once"), ("demand", "once"), ("summa", "-"), ("cannon", "-"))
PARTS = (
    "perfect share",
    "prepared again",
    "slower cores",
    "waiting for the slowest",
    "moving data",
)


def label(split, prepare):
    return split if prepare == "-" else f"{split} {prepare}"


def grouped(rows, *columns):
    """{values of the columns: rows}, in the order of the file."""
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[c] for c in columns), []).append(row)
    return groups


def number(value):
    """Three significant digits, and whole numbers from 1000 on."""
    return f"{value:.0f}" if abs(value) >= 1000 else f"{value:.3g}"


def spread(values):
    """Median (min to max) over the launches."""
    return f"{number(median(values))} ({number(min(values))} to {number(max(values))})"


def faster(mine, other):
    """Times of two jobs: `mine` is called faster only if the ranges do not overlap."""
    return max(mine) < min(other)


def table(head, rows):
    lines = [head, ["---"] * len(head), *rows]
    return "".join("| " + " | ".join(str(cell) for cell in line) + " |\n" for line in lines)


def seconds_of(rows):
    return [float(row["seconds"]) for row in rows]


# ---- kernels


def kernels_table(folder, short=False):
    """`short`: for the README, the smaller size only."""
    rows = read_csv(folder, "kernels")
    smallest = min(int(row["rows"]) for row in rows)
    out = []
    keys = ("rows", "kernel", "processes", "threads")
    for (size, kernel, processes, threads), mine in grouped(rows, *keys).items():
        n = int(size)
        if short and n != smallest:
            continue
        name = kernel
        if kernel == "numpy":
            name = f"NumPy, {threads} thread" + ("" if threads == "1" else "s")
        split = "-" if mine[0]["split"] == "serial" else mine[0]["split"]
        times = seconds_of(mine)
        speed = number(2 * n**3 / median(times) / 1e9)
        line = [name, split, processes, spread(times), speed]
        out.append(line if short else [n, *line])
    head = ["kernel", "split", "processes", "seconds", "GFLOP/s"]
    launches = len({row["launch"] for row in rows})
    note = f"Median (min to max) of {launches} launches."
    if short:
        return f"{table(head, out)}\nSize {smallest} x {smallest}. {note}\n"
    return f"{table(['size', *head], out)}\n{note}\n"


# ---- sizes beside 1024


def near_table(folder):
    rows = read_csv(folder, "near_1024")
    jobs = grouped(rows, "rows", "kernel")
    kernels = list(dict.fromkeys(row["kernel"] for row in rows))
    out = []
    for n in sorted({int(row["rows"]) for row in rows}):
        times = {kernel: seconds_of(jobs[str(n), kernel]) for kernel in kernels}
        ratio = number(median(times["textbook"]) / median(times["packed"]))
        out.append([n, *(spread(times[kernel]) for kernel in kernels), ratio])
    head = ["size", *(f"{kernel}, s" for kernel in kernels), "textbook / packed"]
    launches = len({row["launch"] for row in rows})
    note = f"One process. Seconds, median (min to max) of {launches} launches."
    return f"{table(head, out)}\n{note}\n"


# ---- scaling, parts and ceiling


class Scaling:
    """scaling.csv: the serial time and the lines of every split and number of processes."""

    def __init__(self, folder):
        rows = read_csv(folder, "scaling")
        serial = [row for row in rows if row["split"] == "serial"]
        if not serial:
            raise MissingResults("scaling.csv has no serial run")
        self.size = int(serial[0]["rows"])
        self.serial = seconds_of(serial)
        self.t1 = median(self.serial)
        self.p1 = median(float(row["mean_prepare"]) for row in serial)
        self.jobs = {}
        for (split, prepare, p), mine in grouped(rows, "split", "prepare", "processes").items():
            if split != "serial":
                self.jobs[split, prepare, int(p)] = mine

    def processes(self):
        return sorted({p for _, _, p in self.jobs})

    def times(self, split, prepare, p):
        rows = self.jobs.get((split, prepare, p))
        return seconds_of(rows) if rows else None

    def speedups(self, split, prepare, p):
        times = self.times(split, prepare, p)
        return [self.t1 / seconds for seconds in times] if times else None


def parts(row, t1, p1):
    """One run with p processes cut into five parts that add up to its seconds. t1 and p1:
    the seconds of the serial run, and how many of them it spent preparing."""
    p = int(row["processes"])
    seconds = float(row["seconds"])
    prepare = float(row["mean_prepare"])
    multiply = float(row["mean_multiply"])
    largest = float(row["max_compute"])
    return (
        t1 / p,
        prepare - p1 / p,
        multiply - (t1 - p1) / p,
        largest - prepare - multiply,
        seconds - largest,
    )


def mean_parts(rows, t1, p1):
    """Over the launches."""
    return [fmean(values) for values in zip(*(parts(row, t1, p1) for row in rows))]


def ceilings(rows, kind):
    """{processes: (speed per process, sum of speeds, sum / one process alone)}, each a list
    with one value per launch."""
    launches = {}
    for row in rows:
        if row["kind"] == kind:
            key = int(row["processes"]), row["launch"]
            launches.setdefault(key, []).append(float(row["gflops"]))
    alone = [sum(speeds) for (p, _), speeds in launches.items() if p == 1]
    if not alone:
        raise MissingResults(f"busy.csv has no run of {kind} with 1 process")
    one = median(alone)
    out = {}
    for (p, _), speeds in sorted(launches.items()):
        each, total, ceiling = out.setdefault(p, ([], [], []))
        each.append(fmean(speeds))
        total.append(sum(speeds))
        ceiling.append(sum(speeds) / one)
    return out


def listed(names):
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def who_is_faster(scaling, p):
    """One sentence about the splits with p processes."""
    times = {label(*s): scaling.times(*s, p) for s in SPLITS if scaling.times(*s, p)}
    best = min(times, key=lambda name: median(times[name]))
    beaten = [name for name in times if name != best and faster(times[best], times[name])]
    unclear = [name for name in times if name != best and name not in beaten]
    said = [f"{p} processes: the smallest median is that of {best}"]
    if beaten:
        said.append(f"it is faster than {listed(beaten)}")
    if unclear:
        said.append(f"its range overlaps that of {listed(unclear)}")
    return "; ".join(said) + "."


def once_against_each(scaling):
    wins, others = [], []
    for p in scaling.processes():
        once, each = scaling.times("rows", "once", p), scaling.times("rows", "each", p)
        if once and each and p > 1:
            (wins if faster(once, each) else others).append(str(p))
    said = f"rows once is faster than rows each with {listed(wins)} processes" if wins else ""
    if others:
        no = f"it is not with {listed(others)} processes"
        said = f"{said}; {no}" if said else f"rows once is faster than rows each nowhere: {no}"
    return said + "." if said else ""


def scaling_table(folder, short=False):
    scaling = Scaling(folder)
    ceiling = ceilings(read_csv(folder, "busy"), "busy")
    shown = [p for p in scaling.processes() if not short or p in (1, 2, 4, 8)]
    head = ["processes", *(label(*s) for s in SPLITS)]

    def rows_of(values):
        out = []
        for p in shown:
            cells = [values(*split, p) for split in SPLITS]
            out.append([p, *(spread(cell) if cell else "-" for cell in cells)])
        return out

    speedups = rows_of(scaling.speedups)
    for line in speedups:
        line.append(number(median(ceiling[line[0]][2])) if line[0] in ceiling else "-")
    serial = f"One process without a split, size {scaling.size}: {spread(scaling.serial)} s.\n"
    launches = f"median (min to max) of {len(scaling.serial)} launches"
    sentences = [who_is_faster(scaling, p) for p in shown if p > 1 and (not short or p >= 4)]
    sentences.append(once_against_each(scaling))
    speed_table = f"Speed-up, {launches}:\n\n{table([*head, 'ceiling'], speedups)}"
    out = [serial]
    if not short:
        out.append(f"Seconds, {launches}:\n\n{table(head, rows_of(scaling.times))}")
    out += [speed_table, "".join(f"- {s}\n" for s in sentences if s)]
    return "\n".join(out)


def parts_table(folder, short=False):
    scaling = Scaling(folder)
    out = []
    for split, prepare in SPLITS:
        for p in scaling.processes():
            rows = scaling.jobs.get((split, prepare, p))
            if not rows or (short and (split not in ("rows", "demand") or p not in (4, 8))):
                continue
            values = mean_parts(rows, scaling.t1, scaling.p1)
            total = fmean(seconds_of(rows))
            # + 0.0: a tiny negative part is printed as 0.000, not as -0.000.
            cells = (f"{round(v, 3) + 0.0:.3f}" for v in [*values, total])
            out.append([label(split, prepare), p, *cells])
    note = (
        f"Seconds, size {scaling.size}, means over {len(scaling.serial)} launches. The five "
        "parts add up to the total."
    )
    return f"{table(['split', 'processes', *PARTS, 'total'], out)}\n{note}\n"


def ceiling_table(folder):
    rows = read_csv(folder, "busy")
    kinds = {kind: ceilings(rows, kind) for kind in ("busy", "cached")}
    out = []
    for p in kinds["busy"]:
        line = [p]
        for values in kinds.values():
            each, total, ceiling = values[p]
            line += [spread(each), spread(total), number(median(ceiling))]
        out.append(line)
    head = ["processes"]
    for kind in kinds:
        head += [f"{kind}: GFLOP/s per process", f"{kind}: sum", f"{kind}: ceiling"]
    size = next(row["size"] for row in rows if row["kind"] == "busy")
    note = (
        f"Multiplying only, all processes at the same time; busy: size {size}. Ceiling: the "
        "median sum divided by the median speed of one process alone."
    )
    return f"{table(head, out)}\n{note}\n"


# ---- sizes


def break_even(numbers, wins):
    """The smallest of the sorted sizes from which on `wins` stays true, or None."""
    found = None
    for size in reversed(numbers):
        if not wins[size]:
            break
        found = size
    return found


def sizes_of(folder):
    """{size: {"serial" or split: seconds of every launch}}."""
    out = {}
    for (size, split), mine in grouped(read_csv(folder, "sizes"), "rows", "split").items():
        out.setdefault(int(size), {})[split] = seconds_of(mine)
    return dict(sorted(out.items()))


def sizes_table(folder):
    measured = sizes_of(folder)
    names = ("serial", "rows", "demand", "summa")
    out = []
    for size, times in measured.items():
        if not all(name in times for name in names):
            raise MissingResults(f"sizes.csv lacks a split at size {size}")
        out.append([size, *(spread([1000 * s for s in times[name]]) for name in names)])
    processes = next(r["processes"] for r in read_csv(folder, "sizes") if r["split"] != "serial")
    head = ["size", "1 process, ms"]
    head += [f"{name}, {processes} processes, ms" for name in names[1:]]
    said = []
    for name in names[1:]:
        wins = {n: faster(times[name], times["serial"]) for n, times in measured.items()}
        size = break_even(list(measured), wins)
        said.append(
            f"- {name}: faster than one process from size {size} on.\n"
            if size
            else f"- {name}: not faster than one process at the largest size.\n"
        )
    return f"{table(head, out)}\n{''.join(said)}"


# ---- bytes


def formula(split, p, n):
    """Bytes that move in total, n x n, 8 bytes each, when p divides n evenly."""
    q = round(p**0.5)
    blocks = 3 * (p - 1) / p + 2 * (q - 1)
    elements = {
        "rows": (p - 1) * (1 + 2 / p),
        "summa": blocks,
        "cannon": blocks + 2 * (q - 1) / q,
    }
    return 8 * n * n * elements[split]


def bytes_of(folder):
    """{(split, prepare, processes): bytes}, the same in every launch."""
    out = {}
    rows = read_csv(folder, "bytes")
    for (split, prepare, p), mine in grouped(rows, "split", "prepare", "processes").items():
        values = {int(row["bytes"]) for row in mine}
        if len(values) != 1:
            raise MissingResults(f"bytes.csv: {split} with {p} processes moved {sorted(values)}")
        out[split, prepare, int(p)] = values.pop()
    return int(rows[0]["rows"]), out


def bytes_table(folder, short=False):
    n, moved = bytes_of(folder)
    unit = 8 * n * n
    out, uneven = [], []
    counts = sorted({p for _, _, p in moved})
    splits = [s for s in SPLITS if any(key[:2] == s for key in moved)]

    def predicted(split, prepare, p):
        # "once" sends the prepared form of b, which the formula of rows does not describe.
        return None if prepare == "once" else formula(split, p, n)

    def multiple(value):
        return f"{value / unit:.4f}"

    if short:
        for p in counts:
            line = [p]
            for split, prepare in splits:
                value, by_formula = moved.get((split, prepare, p)), predicted(split, prepare, p)
                if value is None:
                    line.append("-")
                elif by_formula is None:
                    line.append(multiple(value))
                else:
                    line.append(f"{multiple(value)} ({multiple(by_formula)})")
                    if round(by_formula) != value:
                        uneven.append(p)
            out.append(line)
        head = ["processes", *(label(*s) for s in splits)]
    else:
        for split, prepare in splits:
            for p in counts:
                value = moved.get((split, prepare, p))
                if value is None:
                    continue
                by_formula = predicted(split, prepare, p)
                known = by_formula is not None
                out.append(
                    [
                        label(split, prepare),
                        p,
                        value,
                        round(by_formula) if known else "-",
                        multiple(value),
                        multiple(by_formula) if known else "-",
                    ]
                )
                if known and round(by_formula) != value:
                    uneven.append(p)
        head = ["split", "processes", "bytes", "bytes by the formula"]
        head += ["measured / n^2", "formula / n^2"]
    note = f"Bytes that reached another process, size n = {n}"
    note += ", in multiples of n^2 elements of 8 bytes (formula in brackets)." if short else "."
    note += (
        " rows once sends b in its prepared form, padded to whole panels; what it moves more "
        "than rows each is that padding."
    )
    if uneven:
        note += (
            f" With {listed([str(p) for p in sorted(set(uneven))])} processes {n} rows do not "
            "divide evenly: process 0 keeps the larger share, so a little less moves than the "
            "formula says."
        )
    return f"{table(head, out)}\n{note}\n"


TABLES = {
    "kernels": ("The kernels, one computer", kernels_table),
    "near_1024": ("Is 1024 a special size?", near_table),
    "scaling": ("More processes", scaling_table),
    "parts": ("Where the time goes", parts_table),
    "ceiling": ("The most this computer can give", ceiling_table),
    "sizes": ("From which size on is it worth it", sizes_table),
    "bytes": ("What moves", bytes_table),
}
IN_README = ("kernels", "scaling", "parts", "bytes")

WORDS = """## What a word means

- **rows, demand, summa, cannon**: the ways to split the work (`src/`). **each**: every process
  prepares b for the packed kernel itself; **once**: process 0 prepares it and sends the result.
- **speed-up**: median seconds of one process divided by the seconds of the run.
- **perfect share**: the serial time divided by the number of processes p. **prepared again**: the
  mean time spent preparing b, minus the serial preparing time divided by p. **slower cores**: the
  mean time spent multiplying, minus the serial multiplying time divided by p. **waiting for the
  slowest**: the largest compute time of one process minus the mean one. **moving data**: the rest
  of the run.
- A job is called faster than another only if their ranges do not overlap.
"""


def summary(tables):
    out = ["# Results\n\nMade by `experiments/report.py` from the CSV files in this folder.\n"]
    out += [f"## {TABLES[name][0]}\n\n{text}" for name, text in tables.items()]
    return "\n".join([*out, WORDS])


def summary_tables(folder):
    """Every table of the summary. The sizes beside 1024 are left out until measured."""
    return {
        name: make(folder)
        for name, (_, make) in TABLES.items()
        if name != "near_1024" or (Path(folder) / "near_1024.csv").is_file()
    }


def readme_tables(folder):
    """The tables of the README, shorter than those of the summary."""
    return {name: TABLES[name][1](folder, short=True) for name in IN_README}


def fill_readme(text, tables):
    def block(match):
        name = match.group(2)
        if name not in tables:
            raise MissingResults(f"the README asks for an unknown table: {name}")
        return match.group(1) + tables[name] + match.group(3)

    return BLOCK.sub(block, text)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--readme", type=Path, help="default: README.md, for the real results")
    args = parser.parse_args(argv)
    readme = args.readme
    if readme is None and args.results.resolve() == RESULTS:
        readme = ROOT / "README.md"
    try:
        tables = summary_tables(args.results)
        if readme is not None:
            old = readme.read_text(encoding="utf-8")
            new = fill_readme(old, readme_tables(args.results))
            if new != old:
                readme.write_text(new, encoding="utf-8", newline="\n")
    except MissingResults as error:
        print(error, file=sys.stderr)
        return 1
    (args.results / "summary.md").write_text(summary(tables), encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
