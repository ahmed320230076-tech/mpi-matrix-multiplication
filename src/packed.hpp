// The fast kernel, after Goto and van de Geijn, "Anatomy of High-Performance Matrix
// Multiplication", ACM TOMS 2008.
#pragma once

#include "matrix.hpp"

namespace packed {

// Rows and columns of c that are kept in registers together. The columns are also the
// width of a panel of b.
int tile_rows();
int tile_cols();

// cols rounded up to whole panels.
int padded_cols(int cols);

// Copies b (inner x cols) into panels that the inner loop can read from front to back.
// `panels` gets inner x padded_cols(cols) elements; what b does not fill is zero.
void pack(const double* b, int inner, int cols, int stride, Buffer& panels);

// c += a * b with b given as packed panels.
void multiply_add(const double* panels, int inner, int cols, const double* a, int rows,
                  int a_stride, double* c, int c_stride);

}  // namespace packed
