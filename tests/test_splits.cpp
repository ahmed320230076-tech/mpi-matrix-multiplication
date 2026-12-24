// Every split, on as many processes as CTest starts, must give exactly the textbook product
// and move exactly the bytes that the formulas predict; rows and demand with b prepared by
// each process and once. The clock must put preparing and multiplying where they belong.
#include <mpi.h>

#include <algorithm>
#include <random>
#include <vector>

#include "algorithms.hpp"
#include "grid.hpp"
#include "meter.hpp"
#include "packed.hpp"
#include "split.hpp"
#include "test_check.hpp"
#include "window.hpp"

namespace {

int rank = 0;
int processes = 0;

// For test_demand_shares_the_work.
bool others_first = false;
constexpr int kTook = 7;
constexpr int kGoOn = 8;

// Process 0: returns when every other process has its first bundle, and lets them go on. It
// gives up after 20 seconds, so that a split in which the others take nothing fails the test
// and does not hang.
void wait_for_the_others() {
    const double end = MPI_Wtime() + 20.0;
    std::vector<int> waiting;
    while (static_cast<int>(waiting.size()) < processes - 1 && MPI_Wtime() < end) {
        int there = 0;
        MPI_Status status;
        PMPI_Iprobe(MPI_ANY_SOURCE, kTook, MPI_COMM_WORLD, &there, &status);
        if (!there) continue;
        PMPI_Recv(nullptr, 0, MPI_INT, status.MPI_SOURCE, kTook, MPI_COMM_WORLD,
                  MPI_STATUS_IGNORE);
        waiting.push_back(status.MPI_SOURCE);
    }
    for (int other : waiting) PMPI_Send(nullptr, 0, MPI_INT, other, kGoOn, MPI_COMM_WORLD);
}

struct Sizes {
    int rows;
    int inner;
    int cols;
};

using Multiply = ComputeTime (*)(const Job&, Workspace&);

long long elements(int rows, int cols) { return static_cast<long long>(rows) * cols; }

long long total_bytes(long long mine) {
    long long total = 0;
    MPI_Allreduce(&mine, &total, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    return total;
}

// Elements of b as rows and demand send it: prepared once, its columns are rounded up to
// whole panels of the packed kernel.
long long sent_b(Sizes s, Kernel kernel, Prepare prepare) {
    int cols = s.cols;
    if (kernel == Kernel::packed && prepare == Prepare::once)
        while (cols % packed::tile_cols() != 0) ++cols;
    return elements(s.inner, cols);
}

// Elements that process 0 keeps in a grid: its block of a matrix.
long long first_block(int rows, int cols, GridShape shape) {
    return elements(part(rows, shape.rows, 0).count, part(cols, shape.cols, 0).count);
}

// Scattering a and b and gathering c: everything but process 0's own blocks.
long long to_and_from_blocks(Sizes s, GridShape shape) {
    return elements(s.rows, s.inner) - first_block(s.rows, s.inner, shape) +
           elements(s.inner, s.cols) - first_block(s.inner, s.cols, shape) +
           elements(s.rows, s.cols) - first_block(s.rows, s.cols, shape);
}

long long rows_elements(Sizes s, Kernel kernel, Prepare prepare) {
    const int others = s.rows - part(s.rows, processes, 0).count;
    return sent_b(s, kernel, prepare) * (processes - 1) + elements(others, s.inner + s.cols);
}

long long summa_elements(Sizes s) {
    const GridShape shape = summa_shape(processes);
    return to_and_from_blocks(s, shape) + elements(s.rows, s.inner) * (shape.cols - 1) +
           elements(s.inner, s.cols) * (shape.rows - 1);
}

long long cannon_elements(Sizes s) {
    const GridShape shape = cannon_shape(processes);
    const int q = shape.rows;
    // Alignment moves every grid row of a and every grid column of b but the first.
    const long long alignment = elements(s.rows - part(s.rows, q, 0).count, s.inner) +
                                elements(s.inner, s.cols - part(s.cols, q, 0).count);
    const long long shifts = (q - 1) * (elements(s.rows, s.inner) + elements(s.inner, s.cols));
    return to_and_from_blocks(s, shape) + alignment + shifts;
}

// Which rows go to whom is not fixed, but b goes to every worker and each row that a
// worker takes costs a row of a and a row of c.
bool demand_bytes_fit(Sizes s, Kernel kernel, Prepare prepare, long long bytes) {
    const long long b = 8 * sent_b(s, kernel, prepare) * (processes - 1);
    const long long per_row = 8LL * (s.inner + s.cols);
    const long long rest = bytes - b;
    return rest >= 0 && rest <= s.rows * per_row && rest % per_row == 0 &&
           (processes > 1 || rest == 0);
}

void compare(Multiply multiply, Sizes s, Kernel kernel, Prepare prepare, Workspace& work,
             long long expected_elements) {
    // Twice with the same buffers but other numbers, so that nothing left over from the
    // first product can pass for part of the second. c is not zero to begin with.
    for (int repeat = 0; repeat < 2; ++repeat) {
        Matrix a;
        Matrix b;
        Matrix c;
        Matrix expected;
        if (rank == 0) {
            a = random_matrix(s.rows, s.inner, 11 + 2 * repeat);
            b = random_matrix(s.inner, s.cols, 12 + 2 * repeat);
            c = Matrix(s.rows, s.cols);
            std::fill(c.data.begin(), c.data.end(), 77.0);
            expected = Matrix(s.rows, s.cols);
            std::fill(expected.data.begin(), expected.data.end(), 0.0);
            Buffer unused;
            PreparedB(Kernel::textbook, b.data.data(), s.inner, s.cols, s.cols, unused)
                .multiply_add(a.data.data(), s.rows, s.inner, expected.data.data(), s.cols);
        }
        const Job job{s.rows,        s.inner,       s.cols,        kernel,        prepare,
                      a.data.data(), b.data.data(), c.data.data(), MPI_COMM_WORLD};
        const long long before = meter_bytes();
        const ComputeTime time = multiply(job, work);
        const long long bytes = total_bytes(meter_bytes() - before);
        CHECK(time.prepare >= 0.0 && time.multiply >= 0.0);
        CHECK(c.data == expected.data);
        if (multiply == multiply_demand)
            CHECK(demand_bytes_fit(s, kernel, prepare, bytes));
        else
            CHECK(bytes == 8 * expected_elements);
    }
}

// `work` is shared by all sizes, like the repeats of matmul: leftovers must not matter.
void all_splits(Sizes s, Kernel kernel, Workspace (&work)[5]) {
    if (processes == 1) compare(multiply_serial, s, kernel, Prepare::once, work[0], 0);
    for (Prepare prepare : {Prepare::each, Prepare::once}) {
        compare(multiply_rows, s, kernel, prepare, work[1], rows_elements(s, kernel, prepare));
        compare(multiply_demand, s, kernel, prepare, work[2], 0);
    }
    compare(multiply_summa, s, kernel, Prepare::once, work[3], summa_elements(s));
    if (is_square(processes))
        compare(multiply_cannon, s, kernel, Prepare::once, work[4], cannon_elements(s));
}

void test_products() {
    Workspace work[5];
    for (const Sizes s : {Sizes{1, 1, 1}, Sizes{7, 5, 3}, Sizes{3, 40, 2}, Sizes{64, 64, 64},
                          Sizes{37, 41, 29}, Sizes{2, 3, 5}, Sizes{5, 1, 40}, Sizes{300, 2, 3},
                          Sizes{36, 36, 36}})
        for (Kernel kernel : {Kernel::textbook, Kernel::ordered, Kernel::packed})
            all_splits(s, kernel, work);

    std::mt19937 generator(5);  // the same sizes in every process
    const auto up_to = [&](int n) { return 1 + static_cast<int>(generator() % unsigned(n)); };
    for (int trial = 0; trial < 10; ++trial)
        all_splits({up_to(70), up_to(70), up_to(70)}, Kernel::packed, work);
}

// Preparing is counted as preparing, multiplying as multiplying, and a b that was prepared
// elsewhere costs nothing.
void test_clock() {
    const int n = 100;
    const Matrix a = random_matrix(n, n, 1);
    const Matrix b = random_matrix(n, n, 2);
    Matrix c(n, n);
    std::fill(c.data.begin(), c.data.end(), 0.0);
    Buffer storage;

    ComputeTime time;
    TimedPreparedB prepared_b(Kernel::packed, b.data.data(), n, n, n, storage, time);
    CHECK(time.prepare > 0.0 && time.multiply == 0.0);
    const double prepare = time.prepare;
    prepared_b.multiply_add(a.data.data(), n, n, c.data.data(), n);
    CHECK(time.multiply > 0.0 && time.prepare == prepare);

    ComputeTime other;
    TimedPreparedB arrived(PreparedB::from_prepared(Kernel::packed, prepared_b.data(), n, n),
                           other);
    CHECK(other.prepare == 0.0 && other.multiply == 0.0);
    arrived.multiply_add(a.data.data(), n, n, c.data.data(), n);
    CHECK(other.multiply > 0.0 && other.prepare == 0.0);
}

// Who spends time preparing b: everybody, or process 0 alone.
void test_who_prepares() {
    const int n = 100;
    const Matrix a = random_matrix(n, n, 1);
    const Matrix b = random_matrix(n, n, 2);
    Matrix c(n, n);
    for (Multiply multiply : {multiply_rows, multiply_demand}) {
        for (Prepare prepare : {Prepare::each, Prepare::once}) {
            Workspace work;
            const Job job{n,
                          n,
                          n,
                          Kernel::packed,
                          prepare,
                          a.data.data(),
                          b.data.data(),
                          c.data.data(),
                          MPI_COMM_WORLD};
            const ComputeTime time = multiply(job, work);
            if (prepare == Prepare::each || rank == 0)
                CHECK(time.prepare > 0.0);
            else
                CHECK(time.prepare == 0.0);
            // On demand a process may come too late to get any rows.
            CHECK(multiply == multiply_demand || time.multiply > 0.0);
        }
    }
}

// What a process sends to itself does not reach another process and must not be counted.
void test_meter_ignores_self() {
    double out[3] = {1, 2, 3};
    double in[3] = {};
    RootWindow<double> window(MPI_COMM_WORLD, 3);
    const long long before = meter_bytes();
    MPI_Sendrecv(out, 3, MPI_DOUBLE, rank, 0, in, 3, MPI_DOUBLE, rank, 0, MPI_COMM_WORLD,
                 MPI_STATUS_IGNORE);
    if (rank == 0) {
        MPI_Put(out, 3, MPI_DOUBLE, 0, 0, 3, MPI_DOUBLE, window.handle());
        MPI_Win_flush(0, window.handle());
        MPI_Get(in, 3, MPI_DOUBLE, 0, 0, 3, MPI_DOUBLE, window.handle());
        MPI_Win_flush(0, window.handle());
    }
    CHECK(meter_bytes() == before);
}

// The formulas as the README states them, for n x n with n divisible by the grid.
void test_square_formulas() {
    const long long n = 36;
    const Sizes s{36, 36, 36};
    const long long p = processes;
    CHECK(36 % processes != 0 ||
          rows_elements(s, Kernel::packed, Prepare::each) == n * n * (p - 1) * (p + 2) / p);
    const GridShape grid = summa_shape(processes);
    if (grid.rows == grid.cols && 36 % grid.rows == 0) {
        const long long q = grid.rows;
        const long long summa = 3 * n * n * (p - 1) / p + 2 * n * n * (q - 1);
        CHECK(summa_elements(s) == summa);
        CHECK(cannon_elements(s) == summa + 2 * n * n * (q - 1) / q);
    }
}

// What a process puts into or gets from the memory of another is counted, by the caller.
void test_meter_counts_one_sided() {
    double data[3] = {1, 2, 3};
    RootWindow<double> window(MPI_COMM_WORLD, 3);
    const long long before = meter_bytes();
    if (rank == 1) {
        MPI_Put(data, 3, MPI_DOUBLE, 0, 0, 3, MPI_DOUBLE, window.handle());
        MPI_Win_flush(0, window.handle());
        MPI_Get(data, 2, MPI_DOUBLE, 0, 0, 2, MPI_DOUBLE, window.handle());
        MPI_Win_flush(0, window.handle());
    }
    CHECK(meter_bytes() - before == (rank == 1 ? 8 * (3 + 2) : 0));
}

// On demand the others take rows too. Process 0 is held back until each of them has its
// first bundle, so that this does not depend on who is faster.
void test_demand_shares_the_work() {
    const int n = 100;  // more bundles than processes
    const Matrix a = random_matrix(n, n, 1);
    const Matrix b = random_matrix(n, n, 2);
    Matrix c(n, n);
    Workspace work;
    const Job job{n,
                  n,
                  n,
                  Kernel::packed,
                  Prepare::once,
                  a.data.data(),
                  b.data.data(),
                  c.data.data(),
                  MPI_COMM_WORLD};
    others_first = true;
    const ComputeTime time = multiply_demand(job, work);
    CHECK(rank == 0 || time.multiply > 0.0);
}

}  // namespace

// Stands in for MPI_Fetch_and_op, as src/meter.cpp does for other calls. If others_first is
// set, every other process takes one bundle and then waits until all of them have one, and
// process 0 takes its first bundle only after that. So each of the others gets rows.
int MPI_Fetch_and_op(const void* add, void* old, MPI_Datatype type, int target, MPI_Aint offset,
                     MPI_Op op, MPI_Win window) {
    const bool first = others_first;
    others_first = false;
    if (first && rank == 0) wait_for_the_others();
    const int status = PMPI_Fetch_and_op(add, old, type, target, offset, op, window);
    if (first && rank != 0) {
        PMPI_Win_flush(target, window);
        PMPI_Send(nullptr, 0, MPI_INT, 0, kTook, MPI_COMM_WORLD);
        PMPI_Recv(nullptr, 0, MPI_INT, 0, kGoOn, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }
    return status;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &processes);

    test_meter_ignores_self();
    if (processes > 1) test_meter_counts_one_sided();
    test_demand_shares_the_work();
    test_square_formulas();
    test_clock();
    test_who_prepares();
    test_products();

    int failed_anywhere = 0;
    MPI_Allreduce(&failures, &failed_anywhere, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    MPI_Finalize();
    return failed_anywhere == 0 ? 0 : 1;
}
