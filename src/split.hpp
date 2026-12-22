// Cutting n items into parts that differ by at most one item.
#pragma once

#include <algorithm>

struct Part {
    int first;
    int count;
    int end() const { return first + count; }
};

// Part i of n items in `parts` parts. The first n % parts parts get one item more;
// with more parts than items the last parts are empty.
inline Part part(int n, int parts, int i) {
    const int smaller = n / parts;
    const int larger_parts = n % parts;
    return {i * smaller + std::min(i, larger_parts), smaller + (i < larger_parts ? 1 : 0)};
}

// The part that holds item `index`.
inline int owner_of(int n, int parts, int index) {
    int i = 0;
    while (index >= part(n, parts, i).end()) ++i;
    return i;
}

// Rows handed out at a time on demand: about 16 bundles per process, so the last one is
// short, rounded up to the rows the kernel works on together.
inline int bundle_rows(int rows, int processes, int row_block) {
    const int target = std::max(1, rows / (16 * processes));
    return (target + row_block - 1) / row_block * row_block;
}
