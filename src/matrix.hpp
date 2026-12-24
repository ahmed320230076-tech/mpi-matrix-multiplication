// Row-major matrices of doubles and the buffers they live in.
#pragma once

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <random>
#include <stdexcept>
#include <vector>

// std::vector writes zeros into new elements. Buffers that are received into do not need
// that, and with this allocator resize() leaves them as they are.
template <class T>
struct NoInit : std::allocator<T> {
    template <class U>
    struct rebind {
        using other = NoInit<U>;
    };
    template <class U>
    void construct(U* place) {
        ::new (static_cast<void*>(place)) U;
    }
};

using Buffer = std::vector<double, NoInit<double>>;

// Where row `row` starts in a matrix whose rows are `stride` elements apart.
inline std::ptrdiff_t row_start(int row, int stride) {
    return static_cast<std::ptrdiff_t>(row) * stride;
}

inline void copy_block(const double* from, int from_stride, double* to, int to_stride, int rows,
                       int cols) {
    for (int i = 0; i < rows; ++i)
        std::copy_n(from + row_start(i, from_stride), cols, to + row_start(i, to_stride));
}

inline void fill_block(double* to, int stride, int rows, int cols, double value) {
    for (int i = 0; i < rows; ++i) std::fill_n(to + row_start(i, stride), cols, value);
}

// MPI counts elements with an int, so no matrix may have more.
inline bool fits_mpi_count(int rows, int cols) {
    return static_cast<long long>(rows) * cols <= INT_MAX;
}

struct Matrix {
    int rows = 0;
    int cols = 0;
    Buffer data;

    Matrix() = default;
    Matrix(int row_count, int col_count) : rows(row_count), cols(col_count) {
        if (!fits_mpi_count(rows, cols)) throw std::length_error("matrix too large for MPI");
        data.resize(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols));
    }
};

// Whole numbers from -9 to 9: every sum of products is then exact in a double, in any
// order of adding, so two ways of multiplying can be compared with ==.
inline Matrix random_matrix(int rows, int cols, std::uint64_t seed) {
    Matrix matrix(rows, cols);
    std::mt19937_64 generator(seed);
    // Not uniform_int_distribution: its numbers differ between standard libraries.
    for (double& value : matrix.data) value = static_cast<int>(generator() % 19) - 9;
    return matrix;
}

// The two random matrices of one run. Different seeds give different a and different b.
struct Factors {
    Matrix a;
    Matrix b;
};

inline Factors random_factors(int rows, int inner, int cols, std::uint64_t seed) {
    return {random_matrix(rows, inner, 2 * seed), random_matrix(inner, cols, 2 * seed + 1)};
}
