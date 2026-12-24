// Freivalds' check (1977): is c really a * b? Comparing A (B x) with C x for a random
// vector x takes about n^2 steps instead of the n^3 of multiplying again.
#pragma once

#include <cstdint>
#include <vector>

// The check is exact for matrices of whole numbers from -9 to 9 while inner * cols is at
// most this: every sum then stays below 2^53, where doubles hold all whole numbers.
constexpr long long kMaxCheckedTerms = (1LL << 33) / 81;

// The random x of the check: `size` whole numbers below 2^20.
std::vector<double> check_vector(int size, std::uint64_t seed);

// a is rows x inner, b is inner x cols, c is rows x cols, all row-major. A right c is
// always accepted; a wrong one passes with a chance below 1 in a million.
bool product_is_right(const double* a, const double* b, const double* c, int rows, int inner,
                      int cols, std::uint64_t seed);
