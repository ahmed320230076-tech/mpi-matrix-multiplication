// The two plain loop orders, and the choice between the three kernels.
#include "kernel.hpp"

#include "packed.hpp"

namespace {

// The formula as written: each element of c is one row of a times one column of b.
// The column walk jumps `b_stride` elements at every step, which defeats the caches.
void textbook(const double* a, int rows, int a_stride, const double* b, int inner, int cols,
              int b_stride, double* c, int c_stride) {
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            double sum = 0.0;
            for (int k = 0; k < inner; ++k)
                sum += a[row_start(i, a_stride) + k] * b[row_start(k, b_stride) + j];
            c[row_start(i, c_stride) + j] += sum;
        }
    }
}

// The same additions with the two inner loops swapped: b and c are read in memory order,
// and the compiler can use vector instructions.
void ordered(const double* a, int rows, int a_stride, const double* b, int inner, int cols,
             int b_stride, double* c, int c_stride) {
    for (int i = 0; i < rows; ++i) {
        double* out = c + row_start(i, c_stride);
        for (int k = 0; k < inner; ++k) {
            const double value = a[row_start(i, a_stride) + k];
            const double* in = b + row_start(k, b_stride);
            for (int j = 0; j < cols; ++j) out[j] += value * in[j];
        }
    }
}

}  // namespace

int row_block(Kernel kernel) { return kernel == Kernel::packed ? packed::tile_rows() : 1; }

std::ptrdiff_t prepared_size(Kernel kernel, int inner, int cols) {
    return row_start(inner, kernel == Kernel::packed ? packed::padded_cols(cols) : cols);
}

PreparedB::PreparedB(Kernel kernel, const double* data, int inner, int cols, int stride)
    : kernel_(kernel), data_(data), inner_(inner), cols_(cols), stride_(stride) {}

PreparedB::PreparedB(Kernel kernel, const double* b, int inner, int cols, int stride,
                     Buffer& storage)
    : PreparedB(kernel, b, inner, cols, stride) {
    if (kernel_ != Kernel::packed) return;
    packed::pack(b, inner_, cols_, stride_, storage);
    data_ = storage.data();
}

PreparedB PreparedB::from_prepared(Kernel kernel, const double* prepared, int inner, int cols) {
    return PreparedB(kernel, prepared, inner, cols, cols);
}

void PreparedB::multiply_add(const double* a, int rows, int a_stride, double* c,
                             int c_stride) const {
    switch (kernel_) {
        case Kernel::textbook:
            textbook(a, rows, a_stride, data_, inner_, cols_, stride_, c, c_stride);
            break;
        case Kernel::ordered:
            ordered(a, rows, a_stride, data_, inner_, cols_, stride_, c, c_stride);
            break;
        case Kernel::packed:
            packed::multiply_add(data_, inner_, cols_, a, rows, a_stride, c, c_stride);
            break;
    }
}
