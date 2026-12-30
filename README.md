# mpi-matrix-multiplication

[![tests](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)

Eight processes do not make a matrix product eight times faster. On the laptop used here they make it about twice as
fast. This project measures where the rest goes, and compares four ways of splitting the work.

It is a small C++17 program with MPI: four splits (rows, rows on demand, SUMMA, Cannon) and three versions of the
multiplication itself. Python scripts run the measurements, draw the figures and write the tables below.

![Where the time of a run goes, for 1 to 8 processes](results/figures/time_split.png)

## What came out

Size 2048 x 2048 unless stated otherwise, median of 5 launches, on a laptop with 4 cores and 8 hardware threads.

- **The multiplication itself matters most.** At size 1024, working in pieces that fit the caches, with vector
  instructions, makes one process 67 times faster than the textbook loops. Eight processes then add a factor of 2.0.
  The textbook loops on eight processes are still 34 times slower than the good version on one. But 1024 flatters
  the good version: it is a power of two, the worst kind of size for the textbook loops. At sizes 1000, 1023 and
  1025 one process is 31 to 37 times faster.
- **Slower cores cost the most.** With the plain row split, eight processes need 0.206 s, and a perfect
  split would need 0.046 s. Of the difference, 0.073 s is cores that multiply more slowly when all are busy, 0.048 s
  is every process preparing the same matrix again, 0.030 s is moving data and 0.009 s is waiting for the slowest.
  (These are means, so that the parts add up.)
- **The computer sets a ceiling.** Even if all processes only multiply and nothing is moved, this computer gives about
  3.7 times the speed of one process (a measurement, not a law: see Limits). The best split gets 2.5 times.
- **No split is clearly the best on this computer.** Rows on demand has the smallest median time with 2 to 7
  processes. It is clearly faster than others in two places only: with 3 processes it beats rows each, with 5
  rows each and SUMMA. In every other comparison the ranges overlap.
- **Small matrices are not worth it.** Four processes are reliably faster than one from size 768 on with rows and rows
  on demand, and from 1024 on with SUMMA.
- **Grids move less.** With 36 processes the row split moves 36.9 n² numbers and SUMMA 12.9 n². That should matter
  between computers in a network. Inside one computer it did not make SUMMA the winner.

## Try it

You need a C++17 compiler, CMake and Open MPI. On Ubuntu: `sudo apt install g++ cmake libopenmpi-dev openmpi-bin`.

```bash
cmake -B build
cmake --build build -j4
ctest --test-dir build
mpirun -n 4 --mca osc ^ucx build/matmul --split demand --size 2048 --check
```

```
demand split, packed kernel, prepare once, (2048 x 2048) times (2048 x 2048), 4 process(es), grid -
repeat 1: 0.1674 s (mean prepare 0.0020 s, mean multiply 0.1350 s, largest compute 0.1562 s), 152.0 MB moved, check ok
repeat 2: 0.1756 s (mean prepare 0.0020 s, mean multiply 0.1457 s, largest compute 0.1638 s), 149.9 MB moved, check ok
repeat 3: 0.1682 s (mean prepare 0.0019 s, mean multiply 0.1416 s, largest compute 0.1568 s), 151.0 MB moved, check ok
```

| Option | Meaning |
| --- | --- |
| `--split` | `serial`, `rows`, `demand`, `summa` or `cannon` (needs a square number of processes) |
| `--size N` | or `--rows M --inner K --cols N` for (M x K) times (K x N); nothing has to divide evenly |
| `--kernel` | `textbook`, `ordered` or `packed` (default) |
| `--prepare` | `once` (default) or `each`, for `rows` and `demand`: who prepares b for the packed kernel |
| `--check` | test every product, see [below](#how-i-know-the-products-are-right) |
| `--warmup`, `--repeat`, `--seed`, `--csv` | unmeasured runs, measured runs, the random matrices, output as a table |

For more processes than cores add `--use-hwthread-cpus` to `mpirun`, for more than hardware threads `--oversubscribe`.
`--mca osc ^ucx` leaves out a part of Open MPI that prints warnings on some installations. The products are right
with it or without it.

## Four ways to split the work

![Which process holds which part of a, b and c](docs/splits.png)

| Split | How it works | Its weak point |
| --- | --- | --- |
| rows | Every process gets the same number of rows of a, and all of b. | One slow core holds everybody up. |
| demand | Whoever is free takes the next few rows, using a shared counter and one-sided MPI. | More, smaller transfers. |
| summa | Blocks on a grid. One panel after another is broadcast along the rows and columns. | Several rounds of waiting for each other. |
| cannon | Blocks on a square grid. In every step a moves left and b moves up. | Only 4, 9, 16, ... processes. |

How much each one moves, counted by the program and compared with a formula:

<!-- table:bytes -->
| processes | rows each | rows once | summa | cannon |
| --- | --- | --- | --- | --- |
| 1 | 0.0000 (0.0000) | 0.0000 | 0.0000 (0.0000) | 0.0000 (0.0000) |
| 4 | 4.5000 (4.5000) | 4.5667 | 4.2500 (4.2500) | 5.2500 (5.2500) |
| 9 | 9.7778 (9.7778) | 9.9556 | 6.6667 (6.6667) | 8.0000 (8.0000) |
| 16 | 16.8722 (16.8750) | 17.2056 | 8.8125 (8.8125) | 10.3125 (10.3125) |
| 25 | 25.9167 (25.9200) | 26.4500 | 10.8800 (10.8800) | 12.4800 (12.4800) |
| 36 | 36.9444 (36.9444) | 37.7222 | 12.9167 (12.9167) | 14.5833 (14.5833) |

Bytes that reached another process, size n = 360, in multiples of n^2 elements of 8 bytes (formula in brackets). rows once sends b in its prepared form, padded to whole panels; what it moves more than rows each is that padding. With 16 and 25 processes 360 rows do not divide evenly: process 0 keeps the larger share, so a little less moves than the formula says.
<!-- /table -->

## Three versions of the multiplication

- **textbook**: three loops, as in the formula. It walks down the columns of b, which defeats the caches. Size 1024
  takes 2.88 s, 1023 only 1.53 s and 1025 only 1.56 s. The usual explanation: when a row has 1024 numbers, all
  numbers of a column want the same few places in the cache and push each other out.
- **ordered**: the same additions with the two inner loops swapped, so that memory is read in order.
- **packed**: b is first copied into narrow panels (*prepared*). The work is then cut into blocks that fit the caches
  and small tiles that stay in registers. Goto and van de Geijn describe this scheme; unlike theirs, this version does
  not copy a. It uses the vector types of the compiler and no assembly.

<!-- table:kernels -->
| kernel | split | processes | seconds | GFLOP/s |
| --- | --- | --- | --- | --- |
| textbook | - | 1 | 2.97 (2.78 to 3.24) | 0.723 |
| ordered | - | 1 | 0.335 (0.328 to 0.358) | 6.41 |
| packed | - | 1 | 0.0441 (0.0441 to 0.0451) | 48.7 |
| textbook | rows | 4 | 2.12 (1.71 to 2.49) | 1.01 |
| textbook | rows | 8 | 1.5 (1.48 to 1.77) | 1.43 |
| ordered | rows | 4 | 0.204 (0.202 to 0.275) | 10.5 |
| ordered | rows | 8 | 0.213 (0.21 to 0.235) | 10.1 |
| packed | rows | 4 | 0.0258 (0.0217 to 0.0272) | 83.2 |
| packed | rows | 8 | 0.0222 (0.0214 to 0.0251) | 96.7 |
| NumPy, 1 thread | - | 1 | 0.0384 (0.0374 to 0.0432) | 56 |
| NumPy, 8 threads | - | 1 | 0.0118 (0.0113 to 0.013) | 182 |

Size 1024 x 1024. Median (min to max) of 5 launches.
<!-- /table -->

NumPy is a hard opponent. At size 1024, on one thread my packed version takes 15 % longer, and NumPy with 8
threads is 1.9 times faster than my program with 8 processes.

## More processes

![Speed-up of every split for 1 to 8 processes](results/figures/speedup.png)

<!-- table:scaling -->
One process without a split, size 2048: 0.367 (0.354 to 0.374) s.

Speed-up, median (min to max) of 5 launches:

| processes | rows each | rows once | demand once | summa | cannon | ceiling |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 1.02 (0.968 to 1.04) | 0.991 (0.952 to 1.03) | 1.05 (0.929 to 1.09) | - | - | 1 |
| 2 | 1.72 (1.56 to 1.74) | 1.56 (1.25 to 1.67) | 1.88 (1.56 to 1.94) | 1.5 (1.36 to 1.82) | - | 1.79 |
| 4 | 2.04 (1.86 to 2.21) | 2 (1.83 to 2.07) | 2.22 (1.74 to 2.37) | 2.04 (1.27 to 2.21) | 2.03 (1.77 to 2.08) | 2.93 |
| 8 | 1.8 (1.56 to 1.94) | 2.14 (1.89 to 2.56) | 1.86 (1.79 to 2.12) | 2.24 (1.3 to 2.35) | - | 3.03 |

- 4 processes: the smallest median is that of demand once; its range overlaps that of rows each, rows once, summa and cannon.
- 8 processes: the smallest median is that of summa; its range overlaps that of rows each, rows once and demand once.
- rows once is faster than rows each with 5 processes; it is not with 2, 3, 4, 6, 7 and 8 processes.
<!-- /table -->

*each* means that every process prepares b for itself. That takes one process alone 0.006 s, but 0.048 s when eight do
it at the same time. With *once*, process 0 prepares b and sends the result, and this cost disappears. The whole run
becomes clearly faster only with 5 processes.

*ceiling* is a separate measurement: all processes multiply at the same time and nothing is moved.

## Where the time goes

<!-- table:parts -->
| split | processes | perfect share | prepared again | slower cores | waiting for the slowest | moving data | total |
| --- | --- | --- | --- | --- | --- | --- | --- |
| rows each | 4 | 0.092 | 0.011 | 0.038 | 0.018 | 0.021 | 0.180 |
| rows each | 8 | 0.046 | 0.048 | 0.073 | 0.009 | 0.030 | 0.206 |
| rows once | 4 | 0.092 | 0.000 | 0.053 | 0.013 | 0.028 | 0.185 |
| rows once | 8 | 0.046 | 0.001 | 0.070 | 0.010 | 0.039 | 0.166 |
| demand once | 4 | 0.092 | 0.000 | 0.052 | 0.013 | 0.015 | 0.172 |
| demand once | 8 | 0.046 | 0.001 | 0.096 | 0.009 | 0.037 | 0.190 |

Seconds, size 2048, means over 5 launches. The five parts add up to the total.
<!-- /table -->

- **perfect share**: the time of one process divided by the number of processes.
- **prepared again**: preparing b, beyond a fair share of the time one process needs for it.
- **slower cores**: multiplying, beyond a fair share of the time one process needs for it.
- **waiting for the slowest**: the process that computes longest, compared with the average.
- **moving data**: everything else.

For rows on demand, *slower cores* also holds the cost of multiplying small bundles of rows, which is slower even with
one process alone.

Why are the cores slower? Shared memory is not the only reason. Even when four processes multiply small matrices that
stay in the caches of their own cores, each of them reaches only 67 % of the speed it has alone. With more than 4
processes, some also have to share a core. I did not measure the clock rate, so I can't say how much of it that
explains.

![Speed-up of 4 processes against the size of the matrices](results/figures/sizes.png)

At size 32, the row split on four processes takes 5.9 times as long as one process.

## How I know the products are right

- During the measurements every timed product of `matmul` was checked with Freivalds' test: it compares a(bx)
  with cx for a random vector x. The matrices hold whole numbers, so the comparison is exact. A wrong product
  passes with a chance below one in a million.
- The tests compare every split and every kernel with a plain triple loop, element by element, on 1 to 9 processes and
  for sizes that do not divide evenly. They also run with AddressSanitizer and UBSan.
- The bytes are counted by standing in for the MPI calls (MPI's profiling interface). A test fails if the program starts
  to use a call the counter does not know.
- Another test works out the numbers in this text again from the CSV files in `results/`.

## Measure it yourself

Build the program first, as above. The Python packages go into an environment of their own (on Ubuntu this
needs `sudo apt install python3-venv`):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy matplotlib mpi4py pytest
python experiments/run.py      # about half an hour; leave the computer alone
python experiments/report.py   # results/summary.md and the tables in this file
python experiments/plots.py    # the figures
python -m pytest
```

All tables are in [results/summary.md](results/summary.md). The computer and the versions are in
[results/setup.json](results/setup.json).

## Limits

- One laptop, Ubuntu inside Windows (WSL). No network, no second computer, no GPU, and no threads inside a process.
- Times vary. In 10 of the 100 timed jobs the slowest launch took more than 1.5 times as long as the fastest. That is why
  the tables give ranges, and why I call something faster only if the ranges do not overlap.
- The ceiling is a measurement too, not a law: rows on demand reached 1.88 with 2 processes, where the ceiling is 1.79.
- With *once*, the others wait while process 0 prepares b. That time is part of *waiting* and *moving data*.
- Cannon's algorithm could be timed with 4 processes only: no other number from 2 to 8 is a square.

## Where it comes from

It began as a course notebook: a row split in Python that had never been run and that worked only if the rows divided
evenly. [python/row_split.py](python/row_split.py) is that idea for any size:

```bash
mpirun -n 4 python python/row_split.py 1001 500 300
```

## Reading

- L. E. Cannon, *A Cellular Computer to Implement the Kalman Filter Algorithm*, 1969
- R. Freivalds, *Probabilistic Machines Can Use Less Running Time*, 1977
- R. van de Geijn and J. Watts, *SUMMA: Scalable Universal Matrix Multiplication Algorithm*, 1997
- K. Goto and R. van de Geijn, *Anatomy of High-Performance Matrix Multiplication*, 2008

## License

[MIT](LICENSE)
