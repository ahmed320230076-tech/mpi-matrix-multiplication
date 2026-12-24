// Cannon's algorithm (1969) on a q x q grid. Blocks of a move left and blocks of b move up,
// so that in each of q steps every process holds a block of a and a block of b that belong
// to the same part of the inner dimension.
//
// Process (row, col) starts with part `col` of a and part `row` of b. After the alignment
// and s shifts it holds part (row + col + s) % q of both. That is why uneven blocks work:
// each process can tell the size of what it holds and of what arrives.
#include "algorithms.hpp"
#include "blocks.hpp"
#include "grid.hpp"
#include "split.hpp"

namespace {

// Passes `block` on by `steps` places towards lower ranks of the ring and receives
// `arriving` elements in its place.
void shift(Buffer& block, Buffer& spare, int leaving, int arriving, MPI_Comm ring, int steps) {
    if (steps == 0) return;
    int rank = 0;
    int size = 0;
    MPI_Comm_rank(ring, &rank);
    MPI_Comm_size(ring, &size);
    const int to = (rank - steps + size) % size;
    const int from = (rank + steps) % size;
    spare.resize(static_cast<std::size_t>(arriving));
    MPI_Sendrecv(block.data(), leaving, MPI_DOUBLE, to, 0, spare.data(), arriving, MPI_DOUBLE,
                 from, 0, ring, MPI_STATUS_IGNORE);
    block.swap(spare);
}

}  // namespace

ComputeTime multiply_cannon(const Job& job, Workspace& work) {
    int rank = 0;
    int processes = 0;
    MPI_Comm_rank(job.comm, &rank);
    MPI_Comm_size(job.comm, &processes);
    const GridShape shape = cannon_shape(processes);
    const int q = shape.rows;
    const Grid grid(job.comm, shape);
    const auto a_blocks = grid_blocks(job.rows, job.inner, shape);
    const auto b_blocks = grid_blocks(job.inner, job.cols, shape);
    const auto c_blocks = grid_blocks(job.rows, job.cols, shape);
    const Block mine = c_blocks[static_cast<std::size_t>(rank)];
    const int rows = mine.rows.count;
    const int cols = mine.cols.count;
    // Elements of the block of a or of b for part k of the inner dimension.
    const auto a_size = [&](int k) { return rows * part(job.inner, q, k).count; };
    const auto b_size = [&](int k) { return part(job.inner, q, k).count * cols; };

    // The blocks of a and b travel, so process 0 needs copies of its own ones too.
    work.a.resize(static_cast<std::size_t>(a_size(grid.col)));
    work.b.resize(static_cast<std::size_t>(b_size(grid.row)));
    if (rank == 0) {
        const int width = part(job.inner, q, 0).count;
        copy_block(job.a, job.inner, work.a.data(), width, rows, width);
        copy_block(job.b, job.cols, work.b.data(), cols, width, cols);
    }
    scatter_blocks(job.a, job.inner, a_blocks, work.a.data(), job.comm);
    scatter_blocks(job.b, job.cols, b_blocks, work.b.data(), job.comm);

    // Alignment: grid row i moves its a left by i, grid column j moves its b up by j.
    const int start = (grid.row + grid.col) % q;
    shift(work.a, work.spare, a_size(grid.col), a_size(start), grid.along_row, grid.row);
    shift(work.b, work.spare, b_size(grid.row), b_size(start), grid.along_col, grid.col);

    // As in summa, process 0 writes its block straight into c.
    double* c = job.c;
    int c_stride = job.cols;
    if (rank != 0) {
        work.c.resize(static_cast<std::size_t>(mine.size()));
        c = work.c.data();
        c_stride = cols;
    }

    ComputeTime time;
    fill_block(c, c_stride, rows, cols, 0.0);
    for (int step = 0; step < q; ++step) {
        const int k = (start + step) % q;
        const int width = part(job.inner, q, k).count;
        TimedPreparedB prepared_b(job.kernel, work.b.data(), width, cols, cols, work.panels, time);
        prepared_b.multiply_add(work.a.data(), rows, width, c, c_stride);
        if (step + 1 == q) break;  // nobody needs the blocks after the last step
        const int next = (k + 1) % q;
        shift(work.a, work.spare, a_size(k), a_size(next), grid.along_row, 1);
        shift(work.b, work.spare, b_size(k), b_size(next), grid.along_col, 1);
    }

    gather_blocks(c, job.c, job.cols, c_blocks, job.comm);
    return time;
}
