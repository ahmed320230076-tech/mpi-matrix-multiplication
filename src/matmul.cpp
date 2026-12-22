// matmul: multiplies two random matrices with the chosen split and kernel, and times it.
#include <mpi.h>

#include <algorithm>
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

#include "algorithms.hpp"
#include "check.hpp"
#include "grid.hpp"
#include "meter.hpp"
#include "options.hpp"

namespace {

constexpr int kWrongProduct = 1;
constexpr int kBadOptions = 2;
constexpr int kFailure = 3;

using Multiply = ComputeTime (*)(const Job&, Workspace&);

Multiply function_of(Split split) {
    switch (split) {
        case Split::serial: return multiply_serial;
        case Split::rows: return multiply_rows;
        case Split::demand: return multiply_demand;
        case Split::summa: return multiply_summa;
        case Split::cannon: return multiply_cannon;
    }
    return nullptr;
}

std::string grid_name(Split split, int processes) {
    if (split != Split::summa && split != Split::cannon) return "-";
    const GridShape shape =
        split == Split::summa ? summa_shape(processes) : cannon_shape(processes);
    return std::to_string(shape.rows) + "x" + std::to_string(shape.cols);
}

// One run, as process 0 sees it.
struct Measurement {
    double seconds;        // from a barrier until c is complete at process 0
    double mean_prepare;   // over the processes
    double mean_multiply;  // over the processes
    double max_compute;    // the largest prepare + multiply of one process
    long long bytes;  // matrix data that reached another process, all processes together
};

Measurement measure(Multiply multiply, const Job& job, Workspace& work, int processes) {
    MPI_Barrier(job.comm);
    const long long bytes_before = meter_bytes();
    const double start = MPI_Wtime();
    const ComputeTime time = multiply(job, work);
    const double seconds = MPI_Wtime() - start;
    const long long bytes = meter_bytes() - bytes_before;

    const double mine[2] = {time.prepare, time.multiply};
    const double both = time.prepare + time.multiply;
    double sum[2] = {0.0, 0.0};
    double max = 0.0;
    long long total_bytes = 0;
    MPI_Reduce(mine, sum, 2, MPI_DOUBLE, MPI_SUM, 0, job.comm);
    MPI_Reduce(&both, &max, 1, MPI_DOUBLE, MPI_MAX, 0, job.comm);
    MPI_Reduce(&bytes, &total_bytes, 1, MPI_LONG_LONG, MPI_SUM, 0, job.comm);
    return {seconds, sum[0] / processes, sum[1] / processes, max, total_bytes};
}

void print_heading(const Options& o, int processes) {
    if (o.csv)
        std::printf(
            "split,kernel,prepare,rows,inner,cols,processes,grid,repeat,seconds,mean_prepare,"
            "mean_multiply,max_compute,bytes,check\n");
    else
        std::printf(
            "%s split, %s kernel, prepare %s, (%d x %d) times (%d x %d), %d process(es), "
            "grid %s\n",
            split_name(o.split), kernel_name(o.kernel), prepare_name(o), o.rows, o.inner, o.inner,
            o.cols, processes, grid_name(o.split, processes).c_str());
}

void print_line(const Options& o, int processes, int repeat, const Measurement& m) {
    const char* checked = o.check ? "ok" : "-";
    if (o.csv)
        std::printf("%s,%s,%s,%d,%d,%d,%d,%s,%d,%.9f,%.9f,%.9f,%.9f,%lld,%s\n",
                    split_name(o.split), kernel_name(o.kernel), prepare_name(o), o.rows, o.inner,
                    o.cols, processes, grid_name(o.split, processes).c_str(), repeat, m.seconds,
                    m.mean_prepare, m.mean_multiply, m.max_compute, m.bytes, checked);
    else
        std::printf(
            "repeat %d: %.4f s (mean prepare %.4f s, mean multiply %.4f s, largest compute "
            "%.4f s), %.1f MB moved, check %s\n",
            repeat, m.seconds, m.mean_prepare, m.mean_multiply, m.max_compute,
            static_cast<double>(m.bytes) / 1e6, checked);
    std::fflush(stdout);
}

int run(const Options& o, MPI_Comm comm) {
    int rank = 0;
    int processes = 0;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &processes);
    Matrix a;
    Matrix b;
    Matrix c;
    if (rank == 0) {
        a = random_matrix(o.rows, o.inner, 2 * o.seed);
        b = random_matrix(o.inner, o.cols, 2 * o.seed + 1);
        c = Matrix(o.rows, o.cols);
        print_heading(o, processes);
    }
    const Job job{o.rows,        o.inner,       o.cols,        o.kernel, o.prepare,
                  a.data.data(), b.data.data(), c.data.data(), comm};
    const Multiply multiply = function_of(o.split);
    Workspace work;

    for (int repeat = 1 - o.warmup; repeat <= o.repeat; ++repeat) {
        // So that a part of c that a split fails to write cannot pass the check with the
        // values of the run before.
        std::fill(c.data.begin(), c.data.end(), -0.5);
        const Measurement m = measure(multiply, job, work, processes);
        if (repeat < 1) continue;  // warm-up: buffers get allocated, caches filled

        int right = 1;
        if (o.check && rank == 0)
            right = product_is_right(job.a, job.b, job.c, o.rows, o.inner, o.cols, o.seed);
        if (o.check) MPI_Bcast(&right, 1, MPI_INT, 0, comm);
        if (!right) {
            if (rank == 0)
                std::fprintf(stderr, "matmul: wrong product from the %s split in repeat %d\n",
                             split_name(o.split), repeat);
            return kWrongProduct;
        }
        if (rank == 0) print_line(o, processes, repeat, m);
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank = 0;
    int processes = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &processes);
    int status = 0;
    try {
        const std::vector<std::string> words(argv + 1, argv + argc);
        status = run(parse_options(words, processes), MPI_COMM_WORLD);
    } catch (const BadOptions& error) {
        // Every process sees the same command line and gets here, so all can leave
        // in the normal way and one of them speaks.
        if (rank == 0) std::fprintf(stderr, "matmul: %s\n", error.what());
        status = kBadOptions;
    } catch (const std::exception& error) {
        // Perhaps only this process failed: the others would wait for it for ever.
        std::fprintf(stderr, "matmul: process %d: %s\n", rank, error.what());
        MPI_Abort(MPI_COMM_WORLD, kFailure);
    }
    MPI_Finalize();
    return status;
}
