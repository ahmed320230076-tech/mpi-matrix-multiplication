// A very small test helper: CHECK prints what failed and counts it.
#pragma once

#include <cstdio>

inline int failures = 0;

inline void check(bool passed, const char* condition, const char* file, int line) {
    if (passed) return;
    // Enough to find the mistake; a broken kernel fails thousands of times.
    if (++failures <= 10)
        std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", file, line, condition);
}

#define CHECK(condition) check((condition), #condition, __FILE__, __LINE__)
