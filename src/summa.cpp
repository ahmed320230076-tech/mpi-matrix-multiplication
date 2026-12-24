// SUMMA (van de Geijn and Watts, 1997). Processes form a grid; each holds one block of a,
// b and c. For one panel of the inner dimension after another, the processes that hold
// that panel of a broadcast it along their rows, those that hold that panel of b
// broadcast it down their columns, and everybody adds the product to its block of c.
#include <algorithm>

#include "algorithms.hpp"
#include "blocks.hpp"
#include "grid.hpp"
#include "split.hpp"

namespace {

// This process's blocks and where they are. Process 0 uses its blocks where they already
// lie in the whole matrices; the others have them in their own buffers.
struct Own {
    Block a_block;
    Block b_block;
    Block c_block;
    const double* a;
    const double* b;
    double* c;
    int a_stride;
    int b_stride;
    int c_stride;
};

// The panel of the inner dimension that starts at `first`. It ends where a block of a or
// of b ends, whichever comes first, so that one process in each row and column has it all.
struct Panel {
    int first;
    int width;
    int a_owner;  // the grid column that holds these columns of a
    int b_owner;  // the grid row that holds these rows of b
};

Panel panel_at(int first, int inner, GridShape shape) {
    const int a_owner = owner_of(inner, shape.cols, first);
    const int b_owner = owner_of(inner, shape.rows, first);
    const int end = std::min(part(inner, shape.cols, a_owner).end(),
                             part(inner, shape.rows, b_owner).end());
    return {first, end - first, a_owner, b_owner};
}

void broadcast_a_panel(const Panel& panel, const Own& own, const Grid& grid, Buffer& buffer) {
    const int rows = own.a_block.rows.count;
    buffer.resize(static_cast<std::size_t>(rows) * static_cast<std::size_t>(panel.width));
    if (grid.col == panel.a_owner)
        copy_block(own.a + (panel.first - own.a_block.cols.first), own.a_stride, buffer.data(),
                   panel.width, rows, panel.width);
    MPI_Bcast(buffer.data(), rows * panel.width, MPI_DOUBLE, panel.a_owner, grid.along_row);
}

void broadcast_b_panel(const Panel& panel, const Own& own, const Grid& grid, Buffer& buffer) {
    const int cols = own.b_block.cols.count;
    buffer.resize(static_cast<std::size_t>(panel.width) * static_cast<std::size_t>(cols));
    if (grid.row == panel.b_owner)
        copy_block(own.b + row_start(panel.first - own.b_block.rows.first, own.b_stride),
                   own.b_stride, buffer.data(), cols, panel.width, cols);
    MPI_Bcast(buffer.data(), panel.width * cols, MPI_DOUBLE, panel.b_owner, grid.along_col);
}

}  // namespace

ComputeTime multiply_summa(const Job& job, Workspace& work) {
    int rank = 0;
    int processes = 0;
    MPI_Comm_rank(job.comm, &rank);
    MPI_Comm_size(job.comm, &processes);
    const GridShape shape = summa_shape(processes);
    const Grid grid(job.comm, shape);
    const auto a_blocks = grid_blocks(job.rows, job.inner, shape);
    const auto b_blocks = grid_blocks(job.inner, job.cols, shape);
    const auto c_blocks = grid_blocks(job.rows, job.cols, shape);

    const auto me = static_cast<std::size_t>(rank);
    Own own{a_blocks[me], b_blocks[me], c_blocks[me], job.a,    job.b,
            job.c,        job.inner,    job.cols,     job.cols};
    if (rank != 0) {
        work.a.resize(static_cast<std::size_t>(own.a_block.size()));
        work.b.resize(static_cast<std::size_t>(own.b_block.size()));
        work.c.resize(static_cast<std::size_t>(own.c_block.size()));
        own.a = work.a.data();
        own.b = work.b.data();
        own.c = work.c.data();
        own.a_stride = own.a_block.cols.count;
        own.b_stride = own.b_block.cols.count;
        own.c_stride = own.c_block.cols.count;
    }
    scatter_blocks(job.a, job.inner, a_blocks, work.a.data(), job.comm);
    scatter_blocks(job.b, job.cols, b_blocks, work.b.data(), job.comm);

    ComputeTime time;
    const int rows = own.c_block.rows.count;
    const int cols = own.c_block.cols.count;
    fill_block(own.c, own.c_stride, rows, cols, 0.0);
    for (int first = 0; first < job.inner;) {
        const Panel panel = panel_at(first, job.inner, shape);
        broadcast_a_panel(panel, own, grid, work.panel_a);
        broadcast_b_panel(panel, own, grid, work.panel_b);
        TimedPreparedB prepared_b(job.kernel, work.panel_b.data(), panel.width, cols, cols,
                                  work.panels, time);
        prepared_b.multiply_add(work.panel_a.data(), rows, panel.width, own.c, own.c_stride);
        first += panel.width;
    }

    gather_blocks(own.c, job.c, job.cols, c_blocks, job.comm);
    return time;
}
