"""NumPy's product, timed and checked like matmul's, and printed in the same columns.

python experiments/numpy_product.py --size N --repeat R
The number of threads is that of the environment (OPENBLAS_NUM_THREADS).
"""

import argparse
import sys
from time import perf_counter

import numpy as np

HEADER = (
    "split,kernel,prepare,rows,inner,cols,processes,grid,repeat,seconds,mean_prepare,"
    "mean_multiply,max_compute,bytes,check"
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args(argv)
    n = args.size
    random = np.random.default_rng(1)
    a, b = (random.integers(-9, 10, (n, n)).astype(float) for _ in range(2))
    x = random.integers(0, 1 << 20, n).astype(float)
    c = np.zeros((n, n))
    print(HEADER)
    for repeat in range(args.repeat + 1):
        start = perf_counter()
        np.matmul(a, b, out=c)
        seconds = perf_counter() - start
        if repeat == 0:  # the warm-up
            continue
        # Freivalds' check, as in matmul: whole numbers, so == is exact.
        if not np.array_equal(a @ (b @ x), c @ x):
            print("numpy_product: wrong product", file=sys.stderr)
            return 1
        print(f"serial,numpy,-,{n},{n},{n},1,-,{repeat},{seconds:.9f},,,,,ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
