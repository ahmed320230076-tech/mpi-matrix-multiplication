// A block of a row-major matrix is a set of equally spaced row pieces: MPI_Type_vector
// describes that, so process 0 sends straight out of the matrix without packing.
#include "blocks.hpp"

#include <climits>
#include <stdexcept>

namespace {

constexpr int kTag = 0;

// The layout of `block` inside a matrix with `full_cols` columns. Freed by the caller.
MPI_Datatype block_type(const Block& block, int full_cols) {
    MPI_Datatype type;
    MPI_Type_vector(block.rows.count, block.cols.count, full_cols, MPI_DOUBLE, &type);
    MPI_Type_commit(&type);
    return type;
}

std::ptrdiff_t first_element(const Block& block, int full_cols) {
    return row_start(block.rows.first, full_cols) + block.cols.first;
}

}  // namespace

std::vector<Block> grid_blocks(int rows, int cols, GridShape shape) {
    std::vector<Block> blocks;
    for (int r = 0; r < shape.rows; ++r)
        for (int c = 0; c < shape.cols; ++c)
            blocks.push_back({part(rows, shape.rows, r), part(cols, shape.cols, c)});
    return blocks;
}

void scatter_blocks(const double* full, int full_cols, const std::vector<Block>& blocks,
                    double* local, MPI_Comm comm) {
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    if (rank != 0) {
        const int count = blocks[static_cast<std::size_t>(rank)].size();
        if (count > 0) MPI_Recv(local, count, MPI_DOUBLE, 0, kTag, comm, MPI_STATUS_IGNORE);
        return;
    }
    for (std::size_t to = 1; to < blocks.size(); ++to) {
        if (blocks[to].size() == 0) continue;
        MPI_Datatype type = block_type(blocks[to], full_cols);
        MPI_Send(full + first_element(blocks[to], full_cols), 1, type, static_cast<int>(to), kTag,
                 comm);
        MPI_Type_free(&type);
    }
}

void gather_blocks(const double* local, double* full, int full_cols,
                   const std::vector<Block>& blocks, MPI_Comm comm) {
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    if (rank != 0) {
        const int count = blocks[static_cast<std::size_t>(rank)].size();
        if (count > 0) MPI_Send(local, count, MPI_DOUBLE, 0, kTag, comm);
        return;
    }
    for (std::size_t from = 1; from < blocks.size(); ++from) {
        if (blocks[from].size() == 0) continue;
        MPI_Datatype type = block_type(blocks[from], full_cols);
        MPI_Recv(full + first_element(blocks[from], full_cols), 1, type, static_cast<int>(from),
                 kTag, comm, MPI_STATUS_IGNORE);
        MPI_Type_free(&type);
    }
}

namespace {

// Sends the `count` doubles at `at_root` in process 0 into `storage` of all others. Returns
// where the calling process finds them; `at_root` is used by process 0 only.
const double* broadcast(const double* at_root, std::ptrdiff_t count, Buffer& storage,
                        MPI_Comm comm) {
    // Padding can make the prepared form of b a little larger than b itself.
    if (count > INT_MAX) throw std::length_error("b is too large for one MPI message");
    const int elements = static_cast<int>(count);
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    if (rank == 0) {
        // MPI_Bcast only reads the root's buffer, but its signature cannot say so.
        MPI_Bcast(const_cast<double*>(at_root), elements, MPI_DOUBLE, 0, comm);
        return at_root;
    }
    storage.resize(static_cast<std::size_t>(count));
    MPI_Bcast(storage.data(), elements, MPI_DOUBLE, 0, comm);
    return storage.data();
}

}  // namespace

TimedPreparedB share_b(const Job& job, Workspace& work, ComputeTime& time) {
    int rank = 0;
    MPI_Comm_rank(job.comm, &rank);
    if (job.prepare == Prepare::each) {
        const double* b = broadcast(job.b, row_start(job.inner, job.cols), work.b, job.comm);
        return TimedPreparedB(job.kernel, b, job.inner, job.cols, job.cols, work.panels, time);
    }
    const std::ptrdiff_t size = prepared_size(job.kernel, job.inner, job.cols);
    if (rank == 0) {
        TimedPreparedB prepared_b(job.kernel, job.b, job.inner, job.cols, job.cols, work.panels,
                                  time);
        broadcast(prepared_b.data(), size, work.panels, job.comm);
        return prepared_b;
    }
    const double* prepared = broadcast(nullptr, size, work.panels, job.comm);
    const auto arrived = PreparedB::from_prepared(job.kernel, prepared, job.inner, job.cols);
    return TimedPreparedB(arrived, time);
}
