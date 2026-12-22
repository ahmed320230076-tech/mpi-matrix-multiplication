// Processes arranged in rows and columns, rank by rank along the rows.
#pragma once

#include <mpi.h>

#include <cmath>

struct GridShape {
    int rows;
    int cols;
};

// As square as the number of processes allows, never more columns than rows.
inline GridShape summa_shape(int processes) {
    int dims[2] = {0, 0};
    MPI_Dims_create(processes, 2, dims);
    return {dims[0], dims[1]};
}

inline int square_side(int processes) {
    return static_cast<int>(std::lround(std::sqrt(static_cast<double>(processes))));
}

inline bool is_square(int processes) {
    return square_side(processes) * square_side(processes) == processes;
}

// Cannon needs a square grid; the caller has checked is_square.
inline GridShape cannon_shape(int processes) {
    return {square_side(processes), square_side(processes)};
}

// This process's place in a grid, with one communicator for its row (in which its rank is
// its column) and one for its column (in which its rank is its row).
class Grid {
public:
    int row = 0;
    int col = 0;
    MPI_Comm along_row = MPI_COMM_NULL;
    MPI_Comm along_col = MPI_COMM_NULL;

    Grid(MPI_Comm comm, GridShape shape) {
        int rank = 0;
        MPI_Comm_rank(comm, &rank);
        row = rank / shape.cols;
        col = rank % shape.cols;
        MPI_Comm_split(comm, row, col, &along_row);
        MPI_Comm_split(comm, col, row, &along_col);
    }

    ~Grid() {
        MPI_Comm_free(&along_row);
        MPI_Comm_free(&along_col);
    }

    Grid(const Grid&) = delete;
    Grid& operator=(const Grid&) = delete;
};
