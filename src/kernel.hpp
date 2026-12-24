// One process, c += a * b, in three versions.
#pragma once

#include "matrix.hpp"

enum class Kernel { textbook, ordered, packed };

// Who prepares b when the processes of a split all need the whole of it (rows and demand):
// each process its own copy, or process 0 once for all of them.
enum class Prepare { each, once };

// How many rows of a the kernel works on together.
int row_block(Kernel kernel);

// Elements of b (inner x cols) in the prepared form, the one the kernel multiplies with.
// The packed kernel copies b into panels, in which the last one is padded to full width;
// the other two take b as it is.
std::ptrdiff_t prepared_size(Kernel kernel, int inner, int cols);

// The right-hand matrix b (inner x cols), prepared once and then used for any number of
// rows of a. The object only points at its data: `b` and `storage` must stay alive and
// unchanged as long as it is used.
class PreparedB {
public:
    // Prepares b. The packed kernel writes its panels into `storage`.
    PreparedB(Kernel kernel, const double* b, int inner, int cols, int stride, Buffer& storage);

    // A b that is already prepared: a copy of another object's data(), made for the same
    // kernel and sizes.
    static PreparedB from_prepared(Kernel kernel, const double* prepared, int inner, int cols);

    // The prepared form, prepared_size() elements, for sending it to another process. (For
    // textbook and ordered it is b itself, which is in one piece only if stride == cols.)
    const double* data() const { return data_; }

    // c += a * b, where a is rows x inner and c is rows x cols.
    void multiply_add(const double* a, int rows, int a_stride, double* c, int c_stride) const;

private:
    PreparedB(Kernel kernel, const double* data, int inner, int cols, int stride);

    Kernel kernel_;
    const double* data_;  // the panels, or b
    int inner_;
    int cols_;
    int stride_;  // of b; the packed kernel does not need it
};
