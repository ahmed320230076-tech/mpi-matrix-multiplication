// Stands in for src/rows.cpp in matmul_wrong: the right product but for its last element.
#include "algorithms.hpp"

ComputeTime multiply_rows(const Job& job, Workspace& work) {
    int rank = 0;
    MPI_Comm_rank(job.comm, &rank);
    if (rank != 0) return {};
    const ComputeTime time = multiply_serial(job, work);
    job.c[row_start(job.rows, job.cols) - 1] += 1.0;
    return time;
}
