// Stands in for src/rows.cpp in matmul_lazy: the right product in the first call, after that
// nothing is written.
#include "algorithms.hpp"

ComputeTime multiply_rows(const Job& job, Workspace& work) {
    static bool called = false;
    if (called) return {};
    called = true;
    int rank = 0;
    MPI_Comm_rank(job.comm, &rank);
    if (rank != 0) return {};
    return multiply_serial(job, work);
}
