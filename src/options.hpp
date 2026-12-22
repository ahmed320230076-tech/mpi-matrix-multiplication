// The command line of matmul, and the number parsing that probe shares with it.
#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "kernel.hpp"

enum class Split { serial, rows, demand, summa, cannon };

struct Options {
    Split split = Split::serial;
    Kernel kernel = Kernel::packed;
    Prepare prepare = Prepare::once;  // for rows and demand only
    int rows = 0;
    int inner = 0;
    int cols = 0;
    std::uint64_t seed = 1;
    int warmup = 1;
    int repeat = 3;
    bool check = false;
    bool csv = false;
};

// What the user typed cannot be used. The message says why.
struct BadOptions : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// The value of option `name`: a whole number from `minimum` to the largest int.
int parse_number(const std::string& name, const std::string& text, int minimum);

// `words` are the arguments after the program name. Throws BadOptions.
Options parse_options(const std::vector<std::string>& words, int processes);

const char* split_name(Split split);
const char* kernel_name(Kernel kernel);
// "each" or "once", and "-" for the splits that have no such choice.
const char* prepare_name(const Options& options);
