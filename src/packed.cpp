// The fast kernel. The work is cut so that each piece of data is reused while it is still
// close to the processor:
//   - a small tile of c (kRows x kColumns) stays in registers while kBlockDepth products
//     are added to it,
//   - one panel of b (kBlockDepth x kColumns) stays in the level 1 cache while it is used
//     for all rows of the block,
//   - the block of a (kBlockRows x kBlockDepth) stays in the level 2 cache.
#include "packed.hpp"

#include <algorithm>

// Doubles per vector register. The tests override it to try every width.
#ifndef MATMUL_VECTOR_DOUBLES
#if defined(__AVX512F__)
#define MATMUL_VECTOR_DOUBLES 8
#elif defined(__AVX__)
#define MATMUL_VECTOR_DOUBLES 4
#else
#define MATMUL_VECTOR_DOUBLES 2
#endif
#endif

namespace {

// A GCC vector type: + and * work element by element, with no intrinsics.
typedef double Vector __attribute__((vector_size(MATMUL_VECTOR_DOUBLES * sizeof(double))));
// The same, for reading and writing anywhere in an array of doubles. Loading through this
// type compiles to one instruction; std::memcpy into a Vector may be done in two halves
// through the stack, which made this kernel almost three times slower with AVX-512.
typedef double InArray __attribute__((vector_size(MATMUL_VECTOR_DOUBLES * sizeof(double)),
                                      aligned(sizeof(double)), may_alias));

constexpr int kWidth = MATMUL_VECTOR_DOUBLES;
constexpr int kColumns = 2 * kWidth;
// A tile of kRows x 2 vectors needs 2 more registers for b and 1 for a. With 8 doubles
// per register (AVX-512) there are 32 registers, otherwise often only 16.
constexpr int kRows = kWidth == 8 ? 8 : 6;
constexpr int kBlockDepth = 256;
// At most 512 KB of a, less than half of a level 2 cache of 1.25 MB.
constexpr int kBlockRows = 32 * kRows;

// The vector that starts at `first`.
const InArray& vector_at(const double* first) { return *reinterpret_cast<const InArray*>(first); }
InArray& vector_at(double* first) { return *reinterpret_cast<InArray*>(first); }

// c[R][kColumns] += a[R][depth] * panel[depth][kColumns]
template <int R>
void tile(int depth, const double* a, int a_stride, const double* panel, double* c,
          int c_stride) {
    Vector sum[R][2];
#pragma GCC unroll 8
    for (int r = 0; r < R; ++r) {
        sum[r][0] = vector_at(c + row_start(r, c_stride));
        sum[r][1] = vector_at(c + row_start(r, c_stride) + kWidth);
    }

    for (int k = 0; k < depth; ++k) {
        const Vector b0 = vector_at(panel + row_start(k, kColumns));
        const Vector b1 = vector_at(panel + row_start(k, kColumns) + kWidth);
        // Unrolled, so that every element of `sum` can live in its own register.
#pragma GCC unroll 8
        for (int r = 0; r < R; ++r) {
            const double value = a[row_start(r, a_stride) + k];
            sum[r][0] += value * b0;
            sum[r][1] += value * b1;
        }
    }

#pragma GCC unroll 8
    for (int r = 0; r < R; ++r) {
        vector_at(c + row_start(r, c_stride)) = sum[r][0];
        vector_at(c + row_start(r, c_stride) + kWidth) = sum[r][1];
    }
}

// Picks the tile<R> with R == rows, so that the last rows need no second version.
template <int R>
void tile_of(int rows, int depth, const double* a, int a_stride, const double* panel, double* c,
             int c_stride) {
    if (rows == R) {
        tile<R>(depth, a, a_stride, panel, c, c_stride);
    } else if constexpr (R > 1) {
        tile_of<R - 1>(rows, depth, a, a_stride, panel, c, c_stride);
    }
}

// The last panel may hold fewer than kColumns columns (the rest is zero). Its tile works
// on a full-width copy of c, so that nothing beyond the edge of c is touched.
void tile_at_edge(int rows, int width, int depth, const double* a, int a_stride,
                  const double* panel, double* c, int c_stride) {
    double full[kRows * kColumns] = {};
    copy_block(c, c_stride, full, kColumns, rows, width);
    tile_of<kRows>(rows, depth, a, a_stride, panel, full, kColumns);
    copy_block(full, kColumns, c, c_stride, rows, width);
}

// One block of a (rows x depth) times all panels of one depth of b.
void multiply_block(const double* panels, int depth, int cols, const double* a, int rows,
                    int a_stride, double* c, int c_stride) {
    for (int j = 0; j < cols; j += kColumns) {
        const double* panel = panels + row_start(j, depth);
        const int width = std::min(kColumns, cols - j);
        for (int i = 0; i < rows; i += kRows) {
            const int height = std::min(kRows, rows - i);
            const double* left = a + row_start(i, a_stride);
            double* out = c + row_start(i, c_stride) + j;
            if (width == kColumns)
                tile_of<kRows>(height, depth, left, a_stride, panel, out, c_stride);
            else
                tile_at_edge(height, width, depth, left, a_stride, panel, out, c_stride);
        }
    }
}

}  // namespace

namespace packed {

int tile_rows() { return kRows; }

int tile_cols() { return kColumns; }

int padded_cols(int cols) { return (cols + kColumns - 1) / kColumns * kColumns; }

// Layout: for each kBlockDepth rows of b, panels of kColumns columns one after another.
void pack(const double* b, int inner, int cols, int stride, Buffer& panels) {
    const int width = padded_cols(cols);
    // resize() writes nothing into a Buffer: every element is set below, once.
    panels.resize(static_cast<std::size_t>(row_start(inner, width)));
    for (int k = 0; k < inner; k += kBlockDepth) {
        const int depth = std::min(kBlockDepth, inner - k);
        double* block = panels.data() + row_start(k, width);
        for (int j = 0; j < cols; j += kColumns) {
            double* panel = block + row_start(j, depth);
            const int used = std::min(kColumns, cols - j);
            copy_block(b + row_start(k, stride) + j, stride, panel, kColumns, depth, used);
            fill_block(panel + used, kColumns, depth, kColumns - used, 0.0);
        }
    }
}

void multiply_add(const double* panels, int inner, int cols, const double* a, int rows,
                  int a_stride, double* c, int c_stride) {
    for (int k = 0; k < inner; k += kBlockDepth) {
        const int depth = std::min(kBlockDepth, inner - k);
        const double* block = panels + row_start(k, padded_cols(cols));
        for (int i = 0; i < rows; i += kBlockRows)
            multiply_block(block, depth, cols, a + row_start(i, a_stride) + k,
                           std::min(kBlockRows, rows - i), a_stride, c + row_start(i, c_stride),
                           c_stride);
    }
}

}  // namespace packed
