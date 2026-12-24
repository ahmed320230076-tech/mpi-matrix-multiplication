// Split by rows: every process gets some rows of a and all of b, and computes the same
// rows of c.
#include <vector>

#include "algorithms.hpp"
#include "blocks.hpp"
#include "split.hpp"

namespace {

// What Scatterv and Gatherv need: the elements of each process and where they start.
struct RowShares {
    std::vector<int> counts;
    std::vector<int> starts;

    RowShares(int rows, int row_length, int processes) {
        for (int i = 0; i < processes; ++i) {
            const Part share = part(rows, processes, i);
            counts.push_back(share.count * row_length);
            starts.push_back(share.first * row_length);
        }
    }
};

}  // namespace

ComputeTime multiply_rows(const Job& job, Workspace& work) {
    int rank = 0;
    int processes = 0;
    MPI_Comm_rank(job.comm, &rank);
    MPI_Comm_size(job.comm, &processes);
    const int mine = part(job.rows, processes, rank).count;
    const RowShares of_a(job.rows, job.inner, processes);
    const RowShares of_c(job.rows, job.cols, processes);

    // Process 0's rows are the first ones: it reads them in a and writes them into c
    // (MPI_IN_PLACE), so its own share is never copied.
    const double* a = job.a;
    double* c = job.c;
    if (rank == 0) {
        MPI_Scatterv(job.a, of_a.counts.data(), of_a.starts.data(), MPI_DOUBLE, MPI_IN_PLACE, 0,
                     MPI_DOUBLE, 0, job.comm);
    } else {
        work.a.resize(static_cast<std::size_t>(mine) * static_cast<std::size_t>(job.inner));
        work.c.resize(static_cast<std::size_t>(mine) * static_cast<std::size_t>(job.cols));
        MPI_Scatterv(nullptr, nullptr, nullptr, MPI_DOUBLE, work.a.data(), mine * job.inner,
                     MPI_DOUBLE, 0, job.comm);
        a = work.a.data();
        c = work.c.data();
    }
    ComputeTime time;
    TimedPreparedB prepared_b = share_b(job, work, time);
    fill_block(c, job.cols, mine, job.cols, 0.0);
    prepared_b.multiply_add(a, mine, job.inner, c, job.cols);

    if (rank == 0) {
        MPI_Gatherv(MPI_IN_PLACE, 0, MPI_DOUBLE, job.c, of_c.counts.data(), of_c.starts.data(),
                    MPI_DOUBLE, 0, job.comm);
    } else {
        MPI_Gatherv(c, mine * job.cols, MPI_DOUBLE, nullptr, nullptr, nullptr, MPI_DOUBLE, 0,
                    job.comm);
    }
    return time;
}
