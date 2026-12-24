"""The split by rows with mpi4py, for any number of rows and processes.

mpirun -n 4 python python/row_split.py ROWS INNER COLS
"""

import sys

import numpy as np
from mpi4py import MPI


def row_counts(rows, processes):
    """Rows of each process: the first rows % processes processes get one row more."""
    counts = np.full(processes, rows // processes)
    counts[: rows % processes] += 1
    return counts


def multiply(comm, a, b):
    """Return a @ b at process 0 (None elsewhere). Only process 0 passes a and b."""
    rank, processes = comm.Get_rank(), comm.Get_size()
    rows, inner, cols = comm.bcast((*a.shape, b.shape[1]) if rank == 0 else None)

    counts = row_counts(rows, processes)
    starts = np.cumsum(counts) - counts

    local_a = np.empty((counts[rank], inner))
    parts_of_a = [a, counts * inner, starts * inner, MPI.DOUBLE] if rank == 0 else None
    comm.Scatterv(parts_of_a, local_a, root=0)
    if rank != 0:
        b = np.empty((inner, cols))
    comm.Bcast(b, root=0)

    local_c = local_a @ b

    c = np.empty((rows, cols)) if rank == 0 else None
    parts_of_c = [c, counts * cols, starts * cols, MPI.DOUBLE] if rank == 0 else None
    comm.Gatherv(local_c, parts_of_c, root=0)
    return c


def main(rows, inner, cols):
    comm = MPI.COMM_WORLD
    a = b = None
    if comm.Get_rank() == 0:
        # Whole numbers, so that the result can be compared exactly.
        rng = np.random.default_rng(1)
        a = rng.integers(-9, 10, (rows, inner)).astype(float)
        b = rng.integers(-9, 10, (inner, cols)).astype(float)
    c = multiply(comm, a, b)
    if comm.Get_rank() == 0:
        right = np.array_equal(c, a @ b)
        print(f"{rows}x{inner}x{cols} on {comm.Get_size()} processes:", "ok" if right else "WRONG")
        if not right:
            comm.Abort(1)


if __name__ == "__main__":
    main(*map(int, sys.argv[1:4]))
