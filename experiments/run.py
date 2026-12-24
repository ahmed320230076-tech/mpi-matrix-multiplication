"""Run the experiments and write their CSV files and setup.json.

python experiments/run.py [--build DIR] [--only NAME...] [--quick --out DIR]

Every job is a new launch. All launches of all jobs run one after the other in one random
order, so that a slow minute of the computer does not fall on one job alone. A job that
several experiments need is measured once.
"""

import argparse
import csv
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from outputs import RESULTS, ROOT, write_csv

HERE = Path(__file__).resolve().parent
LAUNCHES = 5
SEED = 1
PAUSE = 1.0  # seconds between launches
THREADS = os.cpu_count()  # hardware threads of this computer
WORK = 0.3  # seconds of repeats inside one launch, at least
SHORTEST = 2e-5  # no repeat is counted as shorter than this
# Rough speeds in FLOP/s. They only choose the number of repeats.
RATE = {"textbook": 1e9, "ordered": 1e10, "packed": 4e10, "numpy": 5e10}
KERNELS = ("textbook", "ordered", "packed")
SIZES = (32, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048)
SQUARES = (1, 4, 9, 16, 25, 36)
NEAR_1024 = (1000, 1023, 1024, 1025)


class RunFailed(Exception):
    pass


@dataclass(frozen=True)
class Job:
    program: str  # matmul, probe or numpy
    size: int
    processes: int = 1
    split: str = "serial"  # of probe: busy or cached
    kernel: str = "packed"
    prepare: str = "-"
    threads: int = 1  # of NumPy
    timed: bool = True  # False: only its bytes are wanted, so 3 repeats are enough
    count: int = 0  # repeats inside one launch; 0: chosen from the size


def kernels(quick):
    n, large = (64, 96) if quick else (1024, 2048)
    jobs = [Job("matmul", n, kernel=k) for k in KERNELS]
    jobs += [Job("matmul", n, p, "rows", k, "once") for k in KERNELS for p in (4, 8)]
    jobs += [
        Job("numpy", size, kernel="numpy", threads=threads)
        for size in (n, large)
        for threads in (1, os.cpu_count())
    ]
    return [*jobs, Job("matmul", large)]


def scaling(quick):
    n, most = (96, 4) if quick else (2048, 8)
    jobs = [Job("matmul", n)]
    for p in range(1, most + 1):
        jobs += [
            Job("matmul", n, p, "rows", prepare="each"),
            Job("matmul", n, p, "rows", prepare="once"),
            Job("matmul", n, p, "demand", prepare="once"),
        ]
    jobs += [Job("matmul", n, p, "summa") for p in range(2, most + 1)]
    return [*jobs, Job("matmul", n, 4, "cannon")]


def busy(quick):
    n, most = (96, 2) if quick else (2048, 8)
    return [
        job
        for p in range(1, most + 1)
        for job in (Job("probe", n, p, "busy"), Job("probe", 128, p, "cached"))
    ]


def sizes(quick):
    return [
        job
        for n in (SIZES[:2] if quick else SIZES)
        for job in (
            Job("matmul", n),
            Job("matmul", n, 4, "rows", prepare="once"),
            Job("matmul", n, 4, "demand", prepare="once"),
            Job("matmul", n, 4, "summa"),
        )
    ]


def bytes_moved(quick):
    n, counts = (36, SQUARES[:3]) if quick else (360, SQUARES)
    splits = (("rows", "each"), ("rows", "once"), ("summa", "-"), ("cannon", "-"))
    return [
        Job("matmul", n, p, split, prepare=prepare, timed=False)
        for p in counts
        for split, prepare in splits
    ]


def near_1024(quick):
    """Is 1024, a power of two, a special size? One process at it and beside it."""
    return [
        Job("matmul", n, kernel=k, count=5)
        for n in ((63, 64, 65) if quick else NEAR_1024)
        for k in KERNELS
    ]


EXPERIMENTS = {
    "kernels": kernels,
    "scaling": scaling,
    "busy": busy,
    "sizes": sizes,
    "bytes": bytes_moved,
    "near_1024": near_1024,
}


def repeats(job, quick=False):
    """An odd number, so that the repeat with the median time is one that ran."""
    if quick:
        return 1 if job.program == "probe" else 3
    if job.count:
        return job.count
    if job.program == "probe" or not job.timed:
        return 3
    seconds = max(2 * job.size**3 / RATE[job.kernel], SHORTEST)
    return max(3, math.ceil(WORK / seconds)) | 1


def mpirun(processes):
    # With up to one process per hardware thread Open MPI waits the same way for all of
    # them. --oversubscribe changes how processes wait, so it is only used beyond that.
    slots = "--use-hwthread-cpus" if processes <= THREADS else "--oversubscribe"
    # The osc "ucx" component only prints warnings here.
    return ["mpirun", slots, "--bind-to", "none", "--mca", "osc", "^ucx", "-n", str(processes)]


def command(job, build, count):
    if job.program == "numpy":
        words = [sys.executable, str(HERE / "numpy_product.py"), "--size", str(job.size)]
        return [*words, "--repeat", str(count)]
    words = [*mpirun(job.processes), str(Path(build) / job.program)]
    if job.program == "probe":
        words += [job.split, *(["--size", str(job.size)] if job.split == "busy" else [])]
    else:
        words += ["--split", job.split, "--kernel", job.kernel, "--size", str(job.size)]
        words += ["--warmup", "1", "--check"]
        if job.prepare != "-":
            words += ["--prepare", job.prepare]
    return [*words, "--repeat", str(count), "--csv"]


def environment(job):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    if job.program == "numpy":
        env.pop("OMP_NUM_THREADS", None)
        env["OPENBLAS_NUM_THREADS"] = str(job.threads)
    return env


def launch(words, env):
    try:
        result = subprocess.run(
            words, env=env, capture_output=True, text=True, timeout=600, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise RunFailed(f"{' '.join(words)}\n{error}") from error
    if result.returncode != 0:
        said = "\n".join(result.stderr.strip().splitlines()[-8:])
        raise RunFailed(f"{' '.join(words)}\nexit code {result.returncode}\n{said}")
    return result.stdout


def median_repeat(job, output, count):
    """The lines of the repeat that counts: the one with the median time (matmul, NumPy), or
    with the median sum of speeds over the processes (probe)."""
    lines = list(csv.DictReader(output.splitlines()))
    if job.program == "probe":
        runs = {}
        for line in lines:
            runs.setdefault(line["repeat"], []).append(line)
        groups = list(runs.values())
        complete = all(len(group) == job.processes for group in groups)
        key = lambda group: sum(float(line["gflops"]) for line in group)  # noqa: E731
    else:
        groups = [[line] for line in lines]
        complete = all(line["check"] == "ok" for line in lines)
        key = lambda group: float(group[0]["seconds"])  # noqa: E731
    if len(groups) != count or not complete:
        raise RunFailed(f"unexpected output of {job}:\n{output[:2000]}")
    return sorted(groups, key=key)[count // 2]


def schedule(jobs, launches):
    plan = [(job, number) for number in range(1, launches + 1) for job in jobs]
    random.Random(SEED).shuffle(plan)
    return plan


def measure(jobs, build, quick):
    """{(job, launch): the lines of its median repeat}."""
    plan = schedule(jobs, 1 if quick else LAUNCHES)
    measured = {}
    started = time.monotonic()
    for done, (job, number) in enumerate(plan, 1):
        count = repeats(job, quick)
        output = launch(command(job, build, count), environment(job))
        measured[job, number] = median_repeat(job, output, count)
        if done % 50 == 0 or done == len(plan):
            minutes = (time.monotonic() - started) / 60
            print(f"{done} of {len(plan)} launches, {minutes:.1f} minutes", flush=True)
        if not quick:
            time.sleep(PAUSE)
    return measured


def lines_of(jobs, measured, quick):
    """The lines of one CSV file: job by job, launch by launch."""
    out = []
    for job in jobs:
        for number in range(1, (1 if quick else LAUNCHES) + 1):
            first = {"launch": number, "repeats": repeats(job, quick)}
            first |= {"size": job.size} if job.program == "probe" else {"threads": job.threads}
            out += [first | line for line in measured[job, number]]
    return out


def first_line(*words):
    return launch(list(words), dict(os.environ)).splitlines()[0]


def setup(build):
    """What the numbers depend on. No names of the computer or its user, no paths, no date."""
    cache = {}
    for line in (Path(build) / "CMakeCache.txt").read_text(encoding="utf-8").splitlines():
        name, separator, value = line.partition("=")
        if separator:
            cache[name.partition(":")[0]] = value
    cpu = {}
    for line in launch(["lscpu"], dict(os.environ, LC_ALL="C")).splitlines():
        name, _, value = line.partition(":")
        cpu[name.strip()] = value.strip()
    kind = cache.get("CMAKE_BUILD_TYPE", "")
    flags = [cache.get("CMAKE_CXX_FLAGS", ""), cache.get(f"CMAKE_CXX_FLAGS_{kind.upper()}", "")]
    if cache.get("MATMUL_NATIVE", "ON") == "ON":
        flags.append("-march=native")
    cores = int(cpu["Core(s) per socket"]) * int(cpu["Socket(s)"])
    import numpy

    return {
        "cpu": cpu["Model name"],
        "cores": cores,
        "hardware_threads": cores * int(cpu["Thread(s) per core"]),
        "compiler": first_line(cache["CMAKE_CXX_COMPILER"], "--version"),
        "flags": " ".join(flag for flag in flags if flag),
        "open_mpi": first_line("ompi_info", "--version"),
        "numpy": numpy.__version__,
        "kernel": platform.release(),
        "mpirun": " ".join(mpirun(THREADS)[1:-2]),
        "mpirun_more_processes": " ".join(mpirun(THREADS + 1)[1:-2]),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--build", type=Path, default=ROOT / "build")
    parser.add_argument("--only", nargs="+", choices=list(EXPERIMENTS), default=list(EXPERIMENTS))
    parser.add_argument("--quick", action="store_true", help="tiny sizes, 1 launch: a check")
    parser.add_argument("--out", type=Path, help="default: results/")
    args = parser.parse_args(argv)
    out = args.out or RESULTS
    if args.quick and out.resolve() == RESULTS:
        parser.error("--quick needs --out with a folder other than results/")
    build = args.build.resolve()
    if not (build / "matmul").is_file() or not (build / "probe").is_file():
        parser.error("no matmul and probe in the folder of --build: build them first")

    jobs = {name: EXPERIMENTS[name](args.quick) for name in args.only}
    try:
        machine = setup(build)
        unique = list(dict.fromkeys(job for name in args.only for job in jobs[name]))
        measured = measure(unique, build, args.quick)
    except RunFailed as error:
        print(f"run.py: a run failed, nothing was written.\n{error}", file=sys.stderr)
        return 1
    out.mkdir(parents=True, exist_ok=True)
    for name in args.only:
        write_csv(out / f"{name}.csv", lines_of(jobs[name], measured, args.quick))
    text = json.dumps(machine, indent=2) + "\n"
    (out / "setup.json").write_text(text, encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
