// Rows on demand: whoever is free takes the next few rows, so a slow core gets fewer of
// them. a and c lie in windows of process 0; a shared counter says which rows are next.
#include <algorithm>

#include "algorithms.hpp"
#include "blocks.hpp"
#include "split.hpp"

namespace {

// Atomically returns the first row not yet taken and moves the counter past the bundle.
long long take(RootWindow<long long>& counter, long long bundle) {
    long long first = 0;
    MPI_Fetch_and_op(&bundle, &first, MPI_LONG_LONG, 0, 0, MPI_SUM, counter.handle());
    MPI_Win_flush(0, counter.handle());
    return first;
}

// out = rows of a times b.
void product_of_rows(TimedPreparedB& prepared_b, const Job& job, const double* a, int rows,
                     double* out) {
    fill_block(out, job.cols, rows, job.cols, 0.0);
    prepared_b.multiply_add(a, rows, job.inner, out, job.cols);
}

// The windows for this job: those of the last one if they have the right size.
SharedProduct& shared_product(const Job& job, Workspace& work) {
    const int a_count = job.rows * job.inner;
    const int c_count = job.rows * job.cols;
    if (!work.shared || work.shared->a_count != a_count || work.shared->c_count != c_count)
        work.shared = std::make_unique<SharedProduct>(job.comm, a_count, c_count);
    return *work.shared;
}

// A worker's turn: fetch the rows of a, multiply, put the rows of c back.
void work_on_bundle(TimedPreparedB& prepared_b, const Job& job, Part rows,
                    SharedProduct& shared, Workspace& work) {
    const int a_count = rows.count * job.inner;
    const int c_count = rows.count * job.cols;
    work.a.resize(static_cast<std::size_t>(a_count));
    work.c.resize(static_cast<std::size_t>(c_count));
    MPI_Get(work.a.data(), a_count, MPI_DOUBLE, 0, MPI_Aint{rows.first} * job.inner, a_count,
            MPI_DOUBLE, shared.a.handle());
    MPI_Win_flush(0, shared.a.handle());
    product_of_rows(prepared_b, job, work.a.data(), rows.count, work.c.data());
    MPI_Put(work.c.data(), c_count, MPI_DOUBLE, 0, MPI_Aint{rows.first} * job.cols, c_count,
            MPI_DOUBLE, shared.c.handle());
    // Only a flush makes sure that the Put has arrived and the buffer may be used again.
    MPI_Win_flush(0, shared.c.handle());
}

}  // namespace

ComputeTime multiply_demand(const Job& job, Workspace& work) {
    int rank = 0;
    int processes = 0;
    MPI_Comm_rank(job.comm, &rank);
    MPI_Comm_size(job.comm, &processes);

    SharedProduct& shared = shared_product(job, work);
    if (rank == 0) {
        std::copy_n(job.a, row_start(job.rows, job.inner), shared.a.data());
        *shared.counter.data() = 0;
    }
    shared.a.sync();
    shared.counter.sync();
    // MPI orders process 0's writes before the others' reads only through a call like this.
    MPI_Barrier(job.comm);
    ComputeTime time;
    TimedPreparedB prepared_b = share_b(job, work, time);
    const int bundle = bundle_rows(job.rows, processes, row_block(job.kernel));
    for (long long next = take(shared.counter, bundle); next < job.rows;
         next = take(shared.counter, bundle)) {
        const int first = static_cast<int>(next);
        const Part rows{first, std::min(bundle, job.rows - first)};
        if (rank == 0)  // its own memory: nothing to fetch or to put back
            product_of_rows(prepared_b, job, job.a + row_start(rows.first, job.inner),
                            rows.count, shared.c.data() + row_start(rows.first, job.cols));
        else
            work_on_bundle(prepared_b, job, rows, shared, work);
    }

    MPI_Barrier(job.comm);  // every bundle has been put
    if (rank == 0) {
        shared.c.sync();
        std::copy_n(shared.c.data(), row_start(job.rows, job.cols), job.c);
    }
    return time;
}
