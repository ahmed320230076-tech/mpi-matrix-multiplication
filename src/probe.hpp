// The arithmetic of probe, apart so that a test can check it without a clock.
#pragma once

// The matrices of "probe cached": three of them fit into the cache that a core has for
// itself.
constexpr int kCachedSize = 128;

// Products that each process of "probe cached" computes per repeat: all processes together
// do about the work of one 2048 x 2048 product.
inline int cached_products(int processes) {
    constexpr int kPerSide = 2048 / kCachedSize;
    return kPerSide * kPerSide * kPerSide / processes;
}

// Billions of floating point operations per second, when `products` products of
// (rows x inner) and (inner x cols) take `seconds`.
inline double gflops(int rows, int inner, int cols, int products, double seconds) {
    return 2.0 * rows * inner * cols * products / seconds / 1e9;
}
