"""pytest starts mpirun on this same file, which then compares row_split with NumPy."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

# Uneven rows, fewer rows than processes, one of everything, wide and tall.
SIZES = [(7, 5, 3), (2, 6, 4), (1, 1, 1), (9, 2, 30), (30, 4, 1)]


def check_under_mpi():
    import numpy as np
    from mpi4py import MPI

    from row_split import multiply, row_counts

    # A wrong balance still gives a right product, so it is looked at on its own.
    for rows in range(20):
        for processes in range(1, 9):
            counts = row_counts(rows, processes)
            assert len(counts) == processes and sum(counts) == rows
            assert max(counts) - min(counts) <= 1

    comm = MPI.COMM_WORLD
    rng = np.random.default_rng(2)
    for rows, inner, cols in SIZES:
        a = b = None
        if comm.Get_rank() == 0:
            a = rng.integers(-9, 10, (rows, inner)).astype(float)
            b = rng.integers(-9, 10, (inner, cols)).astype(float)
        c = multiply(comm, a, b)
        if comm.Get_rank() == 0 and not np.array_equal(c, a @ b):
            print(f"wrong product for {rows}x{inner}x{cols}")
            comm.Abort(1)
        assert (c is None) == (comm.Get_rank() != 0)


def launch(processes, *arguments):
    mpirun = shutil.which("mpirun")
    assert mpirun, "mpirun not found"
    command = [mpirun, "--oversubscribe", "--bind-to", "none", "-n", str(processes)]
    return subprocess.run(
        [*command, sys.executable, *arguments],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )


@pytest.mark.parametrize("processes", [1, 3, 4])
def test_multiply_matches_numpy(processes):
    result = launch(processes, __file__)
    assert result.returncode == 0, result.stdout + result.stderr


def test_script():
    result = launch(3, str(Path(__file__).with_name("row_split.py")), "10", "4", "6")
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == "10x4x6 on 3 processes: ok"


if __name__ == "__main__":
    check_under_mpi()
