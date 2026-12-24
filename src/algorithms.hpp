// The ways to split one product among processes. All of them start with a and b at
// process 0 and end with c at process 0.
#pragma once

#include <mpi.h>

#include <memory>
#include <optional>

#include "kernel.hpp"
#include "matrix.hpp"
#include "window.hpp"

// c = a * b with a (rows x inner) and b (inner x cols). Every process knows the sizes;
// the three matrices exist at process 0 only.
struct Job {
    int rows;
    int inner;
    int cols;
    Kernel kernel;
    Prepare prepare;  // used by rows and demand only
    const double* a;
    const double* b;
    double* c;
    MPI_Comm comm;
};

// demand: a, c and the counter of rows, all at process 0.
struct SharedProduct {
    SharedProduct(MPI_Comm comm, int a_elements, int c_elements)
        : a_count(a_elements), c_count(c_elements), a(comm, a_count), c(comm, c_count),
          counter(comm, 1) {}

    int a_count;
    int c_count;
    RootWindow<double> a;
    RootWindow<double> c;
    RootWindow<long long> counter;
};

// Buffers that are kept from one repeat to the next. To be destroyed before MPI_Finalize.
struct Workspace {
    Buffer a;
    Buffer b;
    Buffer c;
    Buffer spare;  // cannon: where the next block arrives
    Buffer panel_a;  // summa: the panels that are broadcast
    Buffer panel_b;
    Buffer panels;  // the prepared form of b, made here or received
    // demand: kept like the buffers, because new window memory costs page faults.
    std::unique_ptr<SharedProduct> shared;
};

// The seconds one process spent computing.
struct ComputeTime {
    double prepare = 0.0;   // bringing b into the form the kernel multiplies with
    double multiply = 0.0;  // multiplying
};

// The kernel with a clock: it adds what preparing b and multiply_add take to `time`.
class TimedPreparedB {
public:
    // Prepares b.
    TimedPreparedB(Kernel kernel, const double* b, int inner, int cols, int stride,
                   Buffer& storage, ComputeTime& time)
        : time_(time) {
        const double start = MPI_Wtime();
        prepared_.emplace(kernel, b, inner, cols, stride, storage);
        time_.prepare += MPI_Wtime() - start;
    }

    // With a b that was prepared elsewhere: nothing to do, nothing to count.
    TimedPreparedB(const PreparedB& prepared_b, ComputeTime& time)
        : time_(time), prepared_(prepared_b) {}

    const double* data() const { return prepared_->data(); }

    void multiply_add(const double* a, int rows, int a_stride, double* c, int c_stride) {
        const double start = MPI_Wtime();
        prepared_->multiply_add(a, rows, a_stride, c, c_stride);
        time_.multiply += MPI_Wtime() - start;
    }

private:
    ComputeTime& time_;
    std::optional<PreparedB> prepared_;  // optional only so that the clock can start before it
};

// Each of these is called by all processes of job.comm together and returns what the
// calling process spent computing.
ComputeTime multiply_serial(const Job& job, Workspace& work);  // one process only
ComputeTime multiply_rows(const Job& job, Workspace& work);
ComputeTime multiply_demand(const Job& job, Workspace& work);
ComputeTime multiply_summa(const Job& job, Workspace& work);
ComputeTime multiply_cannon(const Job& job, Workspace& work);  // square number of processes
