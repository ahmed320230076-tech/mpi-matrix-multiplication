"""The figures: python experiments/plots.py [--results DIR] [--docs DIR]

time_split.png: where the time of 1 to 8 processes goes. speedup.png: all splits against the
ceiling. sizes.png: from which size on 4 processes pay. splits.png (in docs/): who holds what.
"""

import argparse
import sys
from pathlib import Path
from statistics import fmean, median

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402

from outputs import RESULTS, ROOT, MissingResults, read_csv  # noqa: E402
from report import PARTS, Scaling, ceilings, label, mean_parts, sizes_of  # noqa: E402

INK, QUIET, GRID = "#1a1a19", "#5f5e5a", "#e4e3df"
# Okabe and Ito's colours, which stay apart for colour-blind readers.
BLUE, ORANGE, GREEN, RED, PINK, SKY = (
    "#0072b2",
    "#e69f00",
    "#009e73",
    "#d55e00",
    "#cc79a7",
    "#56b4e9",
)
PART_COLOURS = (BLUE, RED, ORANGE, PINK, SKY)
# (split, prepare): colour and marker.
LINES = {
    ("rows", "each"): (RED, "o"),
    ("rows", "once"): (BLUE, "s"),
    ("demand", "once"): (GREEN, "^"),
    ("summa", "-"): (PINK, "v"),
    ("cannon", "-"): (ORANGE, "D"),
}
PEOPLE = (ORANGE, SKY, GREEN, PINK)  # processes 0 to 3


def save(figure, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    # No "Software" entry: the file then changes only when the picture does.
    figure.savefig(path, dpi=100, metadata={"Software": None})
    plt.close(figure)


def clean(axes):
    axes.grid(axis="y", color=GRID, linewidth=0.8)
    axes.set_axisbelow(True)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)


def apart(heights, gap):
    """The heights of labels, moved up where two would be closer than `gap`."""
    out = list(heights)
    below = None
    for i in sorted(range(len(out)), key=out.__getitem__):
        if below is not None:
            out[i] = max(out[i], below + gap)
        below = out[i]
    return out


def end_labels(axes, ends, gap):
    """`ends`: (text, where the line ends, colour); written to the right of the plot."""
    for (text, (x, y), colour), at in zip(ends, apart([y for _, (_, y), _ in ends], gap)):
        axes.annotate(text, (x, y), (1.015, at), textcoords=("axes fraction", "data"),
                      color=colour, va="center", fontsize=9.5,
                      arrowprops={"arrowstyle": "-", "color": colour, "linewidth": 0.6,
                                  "shrinkA": 0, "shrinkB": 3},
                      annotation_clip=False)  # fmt: skip


def time_split_figure(scaling, path):
    figure, panels = plt.subplots(1, 2, figsize=(8, 4.6), sharey=True)
    figure.subplots_adjust(left=0.09, right=0.99, top=0.73, bottom=0.11, wspace=0.06)
    for axes, key in zip(panels, (("rows", "each"), ("demand", "once"))):
        for p in scaling.processes():
            rows = scaling.jobs.get((*key, p))
            if not rows:
                continue
            up = down = 0.0
            for value, colour in zip(mean_parts(rows, scaling.t1, scaling.p1), PART_COLOURS):
                # A part below zero (less than the share) hangs under the axis.
                base = up if value >= 0 else down
                axes.bar(p, value, bottom=base, width=0.72, color=colour, linewidth=0)
                up, down = (up + value, down) if value >= 0 else (up, down + value)
            total = fmean(float(row["seconds"]) for row in rows)
            axes.hlines(total, p - 0.43, p + 0.43, color=INK, linewidth=1.8)
        axes.set_title(f"{key[0]}, b prepared {key[1]}", fontsize=10.5, color=INK)
        axes.set_xlabel("processes")
        axes.set_xticks(scaling.processes())
        axes.axhline(0, color=QUIET, linewidth=0.8)
        clean(axes)
    panels[0].set_ylabel(f"seconds, size {scaling.size}")
    handles = [Patch(color=colour, label=part) for part, colour in zip(PARTS, PART_COLOURS)]
    handles.append(plt.Line2D([], [], color=INK, linewidth=1.8, label="total"))
    figure.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.005, 0.915), ncols=3,
                  frameon=False, fontsize=9.5)  # fmt: skip
    figure.suptitle(f"Where the time goes (means of {len(scaling.serial)} launches)", x=0.012,
                    ha="left", fontsize=13, color=INK)  # fmt: skip
    save(figure, path)


def error_line(axes, xs, series, colour, marker, **kwargs):
    """The median of every launch list, with a bar from the smallest to the largest."""
    middles = [median(values) for values in series]
    bars = [
        [middle - min(values) for middle, values in zip(middles, series)],
        [max(values) - middle for middle, values in zip(middles, series)],
    ]
    axes.errorbar(xs, middles, bars, color=colour, marker=marker, markersize=6, capsize=3,
                  linewidth=1.8, **kwargs)  # fmt: skip
    return middles


def speedup_figure(scaling, busy, path):
    figure, axes = plt.subplots(figsize=(8, 5))
    figure.subplots_adjust(left=0.08, right=0.8, top=0.9, bottom=0.11)
    counts = scaling.processes()
    most = counts[-1]
    ceiling = ceilings(busy, "busy")
    xs = [p for p in counts if p in ceiling]
    heights = [median(ceiling[p][2]) for p in xs]
    axes.plot(xs, heights, color=QUIET, linestyle="--", linewidth=1.8)
    axes.plot([1, most], [1, most], color=INK, linestyle=":", linewidth=1.5)
    ends = [("ceiling (busy)", (xs[-1], heights[-1]), QUIET), ("perfect", (most, most), INK)]
    for key, (colour, marker) in LINES.items():
        xs = [p for p in counts if scaling.speedups(*key, p)]
        if not xs:
            continue
        series = [scaling.speedups(*key, p) for p in xs]
        if key[0] == "cannon":  # one point: it needs a square number of processes
            error_line(axes, xs, series, colour, marker, linestyle="none")
            point = median(series[0])
            axes.annotate("cannon", (xs[0], point), (xs[0] + 0.35, 0.55 * point),
                          color="#8a5f00", fontsize=9.5,
                          arrowprops={"arrowstyle": "-", "color": "#8a5f00", "linewidth": 0.8,
                                      "shrinkB": 5})  # fmt: skip
        else:
            middles = error_line(axes, xs, series, colour, marker)
            ends.append((label(*key), (xs[-1], middles[-1]), colour))
    end_labels(axes, ends, 0.05 * most)
    axes.set_xlim(0.7, most + 0.15)
    axes.set_ylim(0, most + 0.3)
    axes.set_xticks(counts)
    axes.set_xlabel("processes")
    axes.set_ylabel("speed-up over one process")
    axes.set_title(f"Speed-up, size {scaling.size}", loc="left", fontsize=13, color=INK)
    clean(axes)
    save(figure, path)


def sizes_figure(measured, path):
    figure, axes = plt.subplots(figsize=(8, 4.6))
    figure.subplots_adjust(left=0.08, right=0.85, top=0.9, bottom=0.12)
    numbers = list(measured)
    ends, top = [], 1.0
    for split, key in (("rows", ("rows", "once")), ("demand", ("demand", "once")),
                       ("summa", ("summa", "-"))):  # fmt: skip
        serial = {n: median(measured[n]["serial"]) for n in numbers}
        series = [[serial[n] / seconds for seconds in measured[n][split]] for n in numbers]
        colour, marker = LINES[key]
        middles = error_line(axes, numbers, series, colour, marker)
        ends.append((label(*key), (numbers[-1], middles[-1]), colour))
        top = max(top, *(max(values) for values in series))
    axes.axhline(1, color=INK, linewidth=1)
    axes.text(numbers[0], 1 + 0.02 * top, "as fast as one process", color=INK, fontsize=9)
    end_labels(axes, ends, 0.055 * top)
    axes.set_xscale("log", base=2)
    axes.set_xticks(numbers, [str(n) for n in numbers], fontsize=8.5)
    axes.xaxis.set_minor_formatter(NullFormatter())
    axes.set_xlim(numbers[0] / 1.15, numbers[-1] * 1.08)
    axes.set_ylim(0, 1.08 * top)
    axes.set_xlabel("size n of the n x n matrices (log scale)")
    axes.set_ylabel("speed-up of 4 processes")
    axes.set_title("4 processes against 1, by size", loc="left", fontsize=13, color=INK)
    clean(axes)
    save(figure, path)


def holders(split, matrix):
    """The rectangles of one matrix with 4 processes at the start of the multiplication:
    (column, row, width, height, process), in units of the whole matrix, rows downwards.
    Process None: every process holds all of it."""
    half = 0.5
    cells = [(i, j) for i in range(2) for j in range(2)]
    if split in ("rows", "demand") and matrix == "b":
        return [(0, 0, 1, 1, None)]
    if split == "rows":
        return [(0, p / 4, 1, 1 / 4, p) for p in range(4)]
    if split == "demand":  # a and c lie in windows of process 0
        return [(0, 0, 1, 1, 0)]
    if split == "summa" or matrix == "c":
        return [(j * half, i * half, half, half, i * 2 + j) for i, j in cells]
    # cannon after the alignment: process (r, c) holds block (r, (r + c) % 2) of a and block
    # ((r + c) % 2, c) of b.
    if matrix == "a":
        return [(j * half, i * half, half, half, i * 2 + (j - i) % 2) for i, j in cells]
    return [(j * half, i * half, half, half, ((i - j) % 2) * 2 + j) for i, j in cells]


def splits_figure(path):
    splits = (
        ("rows", "a and c in bands of rows,\nb whole everywhere"),
        ("demand", "a and c at process 0,\nrows fetched when free"),
        ("summa", "blocks on a 2 x 2 grid,\npanels are broadcast"),
        ("cannon", "blocks after the alignment,\nthen a moves left, b up"),
    )
    figure = plt.figure(figsize=(8, 8.6))
    for line, (split, words) in enumerate(splits):
        bottom = 0.71 - 0.213 * line
        figure.text(0.015, bottom + 0.12, split, fontsize=13, color=INK)
        figure.text(0.015, bottom + 0.11, words, fontsize=9.5, color=QUIET, va="top")
        for place, matrix in enumerate("abc"):
            axes = figure.add_axes((0.34 + 0.222 * place, bottom, 0.19, 0.177))
            axes.set_xlim(0, 1)
            axes.set_ylim(1, 0)
            axes.axis("off")
            for x, y, width, height, process in holders(split, matrix):
                if process is None:
                    for p, colour in enumerate(PEOPLE):
                        axes.add_patch(Rectangle((p / 4, 0), 1 / 4, 1, color=colour, linewidth=0))
                    axes.text(0.5, 0.5, "all of b at\nP0, P1, P2, P3", ha="center", va="center",
                              fontsize=9.5, color=INK,
                              bbox={"facecolor": "white", "edgecolor": "none"})  # fmt: skip
                    continue
                axes.add_patch(Rectangle((x, y), width, height, facecolor=PEOPLE[process],
                                         edgecolor="white", linewidth=2))  # fmt: skip
                text = f"all of {matrix} at P0" if width == height == 1 else f"P{process}"
                axes.text(x + width / 2, y + height / 2, text, ha="center", va="center",
                          fontsize=10, color=INK)  # fmt: skip
            if line == 0:
                axes.set_title(matrix, fontsize=13, color=INK)
    figure.text(0.015, 0.965, "Who holds what when 4 processes start to multiply", fontsize=13.5,
                color=INK)  # fmt: skip
    figure.text(0.015, 0.937, "c = a x b. P0 to P3 are the processes.", fontsize=10,
                color=QUIET)  # fmt: skip
    save(figure, path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--docs", type=Path, help="where splits.png goes")
    args = parser.parse_args(argv)
    figures = args.results / "figures"
    docs = args.docs or (ROOT / "docs" if args.results.resolve() == RESULTS else figures)
    try:
        scaling = Scaling(args.results)
        busy, measured = read_csv(args.results, "busy"), sizes_of(args.results)
        time_split_figure(scaling, figures / "time_split.png")
        speedup_figure(scaling, busy, figures / "speedup.png")
        sizes_figure(measured, figures / "sizes.png")
    except MissingResults as error:
        print(error, file=sys.stderr)
        return 1
    splits_figure(docs / "splits.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
