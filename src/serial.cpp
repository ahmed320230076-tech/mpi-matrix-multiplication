// No split: the measure for all the others.
#include "algorithms.hpp"

ComputeTime multiply_serial(const Job& job, Workspace& work) {
    ComputeTime time;
    fill_block(job.c, job.cols, job.rows, job.cols, 0.0);
    TimedPreparedB prepared_b(job.kernel, job.b, job.inner, job.cols, job.cols, work.panels, time);
    prepared_b.multiply_add(job.a, job.rows, job.inner, job.c, job.cols);
    return time;
}
