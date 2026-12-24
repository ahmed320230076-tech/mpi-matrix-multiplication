// Moving matrices, or blocks of them, between process 0 and the others.
#pragma once

#include <mpi.h>

#include <vector>

#include "algorithms.hpp"
#include "grid.hpp"
#include "split.hpp"

// A rectangle of a matrix.
struct Block {
    Part rows;
    Part cols;
    int size() const { return rows.count * cols.count; }
};

// The block of a rows x cols matrix that each process of a grid holds, by rank.
std::vector<Block> grid_blocks(int rows, int cols, GridShape shape);

// Process 0 sends every other process its block of `full`, which arrives row-major in
// `local`. Process 0's own block is not touched: it is already where it belongs.
void scatter_blocks(const double* full, int full_cols, const std::vector<Block>& blocks,
                    double* local, MPI_Comm comm);

// The way back: the `local` blocks of the other processes into `full` at process 0.
void gather_blocks(const double* local, double* full, int full_cols,
                   const std::vector<Block>& blocks, MPI_Comm comm);

// All of b for every process of the rows and demand splits, ready to multiply with. With
// Prepare::each process 0 sends b and every process prepares its copy; with Prepare::once
// process 0 prepares b and sends the prepared form. The result points into `work`.
TimedPreparedB share_b(const Job& job, Workspace& work, ComputeTime& time);
