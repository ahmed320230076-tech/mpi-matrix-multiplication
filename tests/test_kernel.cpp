// Every kernel against a reference written here, for all small sizes, for sizes around the
// block borders of the packed kernel, with strides wider than the rows, and with c inside a
// frame of guard values that must stay as they are, bit for bit. b is used where it was
// prepared and as a copy that "arrived" from elsewhere.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>

#include "kernel.hpp"
#include "packed.hpp"
#include "test_check.hpp"

namespace {

// Adding even a product with zero to -0.0 makes it +0.0, so a kernel that touches a guard
// is found although the value compares equal.
constexpr double kGuard = -0.0;

struct Sizes {
    int rows;
    int inner;
    int cols;
};

// `extra` elements of padding after each row of a, b and c; `calls` pieces of rows of a.
void compare(Sizes s, int extra, int calls) {
    const int a_stride = s.inner + extra;
    const int b_stride = s.cols + extra;
    const int c_stride = s.cols + extra;
    const Matrix a = random_matrix(s.rows, a_stride, 1);
    const Matrix b = random_matrix(s.inner, b_stride, 2);

    // One guard row above and below c, and guards in the padding.
    Matrix start(s.rows + 2, c_stride);
    std::fill(start.data.begin(), start.data.end(), kGuard);
    fill_block(start.data.data() + c_stride, c_stride, s.rows, s.cols, 3.0);

    Buffer expected = start.data;
    for (int i = 0; i < s.rows; ++i)
        for (int k = 0; k < s.inner; ++k)
            for (int j = 0; j < s.cols; ++j)
                expected[static_cast<std::size_t>((i + 1) * c_stride + j)] +=
                    a.data[static_cast<std::size_t>(i * a_stride + k)] *
                    b.data[static_cast<std::size_t>(k * b_stride + j)];

    // The same object serves several groups of rows.
    const int step = std::max(1, (s.rows + calls - 1) / calls);
    const auto check_product = [&](const PreparedB& prepared_b) {
        Buffer c = start.data;
        for (int i = 0; i < s.rows; i += step)
            prepared_b.multiply_add(a.data.data() + row_start(i, a_stride),
                                    std::min(step, s.rows - i),
                                    a_stride, c.data() + row_start(i + 1, c_stride), c_stride);
        CHECK(c.empty() || std::memcmp(c.data(), expected.data(), c.size() * sizeof(double)) == 0);
    };

    for (Kernel kernel : {Kernel::textbook, Kernel::ordered, Kernel::packed}) {
        Buffer storage;
        const PreparedB prepared_b(kernel, b.data.data(), s.inner, s.cols, b_stride, storage);
        check_product(prepared_b);
        // Without packing, data() is b with its padding and cannot be copied as one piece.
        if (kernel != Kernel::packed && extra != 0) continue;
        const Buffer arrived(prepared_b.data(),
                             prepared_b.data() + prepared_size(kernel, s.inner, s.cols));
        check_product(PreparedB::from_prepared(kernel, arrived.data(), s.inner, s.cols));
    }
}

// The prepared form: every element of b once, the rest zero, whatever was in the storage
// before. A b of ones shows this without knowing where each element goes.
void test_prepared_form() {
    const double left_over = std::numeric_limits<double>::quiet_NaN();
    for (const int inner : {1, 3, 300}) {
        for (int cols = 1; cols <= 40; ++cols) {
            Matrix b(inner, cols);
            std::fill(b.data.begin(), b.data.end(), 1.0);
            const std::ptrdiff_t size = prepared_size(Kernel::packed, inner, cols);
            const int width = static_cast<int>(size / inner);
            CHECK(size % inner == 0 && width % packed::tile_cols() == 0);
            CHECK(width >= cols && width < cols + packed::tile_cols());

            Buffer storage;
            storage.assign(static_cast<std::size_t>(size) + 7, left_over);
            const PreparedB prepared_b(Kernel::packed, b.data.data(), inner, cols, cols, storage);
            CHECK(prepared_b.data() == storage.data());
            CHECK(storage.size() == static_cast<std::size_t>(size));
            CHECK(std::count(storage.begin(), storage.end(), 1.0) == row_start(inner, cols));
            CHECK(std::count(storage.begin(), storage.end(), 0.0) == size - row_start(inner, cols));

            // The other two kernels prepare nothing.
            for (Kernel kernel : {Kernel::textbook, Kernel::ordered}) {
                Buffer untouched;
                const PreparedB plain(kernel, b.data.data(), inner, cols, cols, untouched);
                CHECK(plain.data() == b.data.data() && untouched.empty());
                CHECK(prepared_size(kernel, inner, cols) == row_start(inner, cols));
            }
        }
    }
}

}  // namespace

int main() {
    test_prepared_form();

    for (int rows = 0; rows <= 20; ++rows)
        for (int inner = 0; inner <= 20; ++inner)
            for (int cols = 0; cols <= 20; ++cols) compare({rows, inner, cols}, 0, 1);

    // Around 256 (depth of a block) and 192 to 256 (rows of a block).
    for (const Sizes s : {Sizes{9, 255, 33}, Sizes{9, 256, 33}, Sizes{9, 257, 33},
                          Sizes{9, 513, 17}, Sizes{191, 7, 31}, Sizes{193, 7, 31},
                          Sizes{257, 7, 31}, Sizes{300, 300, 40}})
        compare(s, 0, 1);

    std::mt19937 generator(3);
    const auto up_to = [&](int n) { return 1 + static_cast<int>(generator() % unsigned(n)); };
    for (int trial = 0; trial < 60; ++trial)
        compare({up_to(100), up_to(300), up_to(100)}, static_cast<int>(generator() % 5),
                up_to(4));

    return failures == 0 ? 0 : 1;
}
