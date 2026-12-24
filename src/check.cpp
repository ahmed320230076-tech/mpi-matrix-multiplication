// The entries of x are whole numbers below 2^20. A wrong row of c differs from the right
// one by a vector d that is not zero, and d . x = 0 for at most one in 2^20 choices of x.
#include "check.hpp"

#include <random>
#include <vector>

#include "matrix.hpp"

namespace {

std::vector<double> times(const double* matrix, int rows, int cols, const std::vector<double>& x) {
    std::vector<double> result(static_cast<std::size_t>(rows), 0.0);
    for (int i = 0; i < rows; ++i) {
        const double* row = matrix + row_start(i, cols);
        for (int j = 0; j < cols; ++j)
            result[static_cast<std::size_t>(i)] += row[j] * x[static_cast<std::size_t>(j)];
    }
    return result;
}

}  // namespace

std::vector<double> check_vector(int size, std::uint64_t seed) {
    std::mt19937_64 generator(seed);
    std::vector<double> x(static_cast<std::size_t>(size));
    for (double& value : x) value = static_cast<double>(generator() % (1u << 20));
    return x;
}

bool product_is_right(const double* a, const double* b, const double* c, int rows, int inner,
                      int cols, std::uint64_t seed) {
    const std::vector<double> x = check_vector(cols, seed);
    return times(a, rows, inner, times(b, inner, cols, x)) == times(c, rows, cols, x);
}
