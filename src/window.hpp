// Memory of process 0 that the others can read and write without its help (one-sided MPI).
#pragma once

#include <mpi.h>

#include <exception>

// An array of `count` elements at process 0, open to all processes from construction to
// destruction. MPI_Win_allocate gives shared memory on one computer, so an access does not
// wait until process 0 happens to call MPI.
template <class T>
class RootWindow {
public:
    RootWindow(MPI_Comm comm, int count) {
        int rank = 0;
        MPI_Comm_rank(comm, &rank);
        const MPI_Aint bytes = rank == 0 ? MPI_Aint{count} * MPI_Aint{sizeof(T)} : 0;
        MPI_Win_allocate(bytes, sizeof(T), MPI_INFO_NULL, comm, &data_, &window_);
        MPI_Win_lock_all(MPI_MODE_NOCHECK, window_);
    }

    ~RootWindow() {
        // Freeing waits for all processes. After an exception the others will not come:
        // leave it to MPI_Abort.
        if (std::uncaught_exceptions() > 0) return;
        MPI_Win_unlock_all(window_);
        MPI_Win_free(&window_);
    }

    RootWindow(const RootWindow&) = delete;
    RootWindow& operator=(const RootWindow&) = delete;

    MPI_Win handle() const { return window_; }

    // The array itself: for process 0 only.
    T* data() { return data_; }

    // Makes process 0's own loads and stores and the others' accesses see each other.
    void sync() { MPI_Win_sync(window_); }

private:
    MPI_Win window_ = MPI_WIN_NULL;
    T* data_ = nullptr;
};
