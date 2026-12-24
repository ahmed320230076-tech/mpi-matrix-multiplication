// probe: how fast each process multiplies while all of them do. Only multiplying is timed,
// nothing is sent.
//   probe busy --size N: each process multiplies the rows it would get in the rows split.
//                        The matrices do not fit in the cache of a core, so they are
//                        read from the main memory, which all cores share.
//   probe cached:        each process multiplies small matrices of its own, which stay in
//                        its core's cache. What it loses is not the memory's fault.
#include <mpi.h>

#include <algorithm>
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

#include "algorithms.hpp"
#include "matrix.hpp"
#include "options.hpp"
#include "probe.hpp"
#include "split.hpp"

namespace {

struct ProbeOptions {
    bool cached = false;
    int size = 0;
    int repeat = 3;
    bool csv = false;
};

ProbeOptions parse(const std::vector<std::string>& words, int processes) {
    ProbeOptions options;
    if (words.empty() || (words[0] != "busy" && words[0] != "cached"))
        throw BadOptions("the first argument must be busy or cached");
    options.cached = words[0] == "cached";
    for (std::size_t i = 1; i < words.size(); ++i) {
        const std::string& name = words[i];
        if (name == "--csv") {
            options.csv = true;
            continue;
        }
        if (name != "--repeat" && (name != "--size" || options.cached))
            throw BadOptions("unknown option '" + name + "' for " + words[0]);
        if (i + 1 == words.size()) throw BadOptions(name + " needs a value");
        (name == "--size" ? options.size : options.repeat) = parse_number(name, words[++i], 1);
    }
    if (options.cached) return options;
    if (options.size == 0) throw BadOptions("busy needs --size N");
    if (options.size < processes) throw BadOptions("--size must give every process a row");
    if (!fits_mpi_count(options.size, options.size)) throw BadOptions("--size is too large");
    return options;
}

// What one process computes in one repeat: `products` times (rows x inner)(inner x cols).
struct Load {
    int rows;
    int inner;
    int cols;
    int products;
};

Load load_of(const ProbeOptions& options, int rank, int processes) {
    if (options.cached) return {kCachedSize, kCachedSize, kCachedSize, cached_products(processes)};
    const int n = options.size;
    return {part(n, processes, rank).count, n, n, 1};
}

// The speed of this process in each timed repeat.
std::vector<double> speeds_of(const Load& load, int repeats, int rank) {
    const Matrix a = random_matrix(load.rows, load.inner, 2 * static_cast<unsigned>(rank) + 1);
    const Matrix b = random_matrix(load.inner, load.cols, 2 * static_cast<unsigned>(rank) + 2);
    Matrix c(load.rows, load.cols);
    Buffer panels;
    ComputeTime time;
    TimedPreparedB prepared_b(Kernel::packed, b.data.data(), load.inner, load.cols, load.cols,
                              panels, time);

    std::vector<double> speeds;
    for (int repeat = 0; repeat <= repeats; ++repeat) {
        std::fill(c.data.begin(), c.data.end(), 0.0);
        MPI_Barrier(MPI_COMM_WORLD);
        const double before = time.multiply;
        for (int i = 0; i < load.products; ++i)
            prepared_b.multiply_add(a.data.data(), load.rows, load.inner, c.data.data(),
                                    load.cols);
        if (repeat > 0)  // the first one is the warm-up
            speeds.push_back(gflops(load.rows, load.inner, load.cols, load.products,
                                    time.multiply - before));
    }
    return speeds;
}

void probe(const ProbeOptions& options, int rank, int processes) {
    const std::vector<double> mine =
        speeds_of(load_of(options, rank, processes), options.repeat, rank);
    std::vector<double> all(rank == 0 ? static_cast<std::size_t>(processes) * mine.size() : 0);
    MPI_Gather(mine.data(), options.repeat, MPI_DOUBLE, all.data(), options.repeat, MPI_DOUBLE, 0,
               MPI_COMM_WORLD);
    if (rank != 0) return;

    const char* kind = options.cached ? "cached" : "busy";
    if (options.csv) std::printf("kind,processes,rank,repeat,gflops\n");
    for (std::size_t i = 0; i < all.size(); ++i) {
        const int of = static_cast<int>(i) / options.repeat;
        const int repeat = static_cast<int>(i) % options.repeat + 1;
        if (options.csv)
            std::printf("%s,%d,%d,%d,%.4f\n", kind, processes, of, repeat, all[i]);
        else
            std::printf("%s: process %d of %d, repeat %d: %.1f GFLOP/s\n", kind, of, processes,
                        repeat, all[i]);
    }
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
        probe(parse(words, processes), rank, processes);
    } catch (const BadOptions& error) {
        if (rank == 0) std::fprintf(stderr, "probe: %s\n", error.what());
        status = 2;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "probe: process %d: %s\n", rank, error.what());
        MPI_Abort(MPI_COMM_WORLD, 3);
    }
    MPI_Finalize();
    return status;
}
