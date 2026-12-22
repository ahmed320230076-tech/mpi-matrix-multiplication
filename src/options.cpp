#include "options.hpp"

#include <charconv>

#include "check.hpp"
#include "grid.hpp"
#include "matrix.hpp"

namespace {

// In the order of the enums.
const char* const kSplitNames[] = {"serial", "rows", "demand", "summa", "cannon"};
const char* const kKernelNames[] = {"textbook", "ordered", "packed"};
const char* const kPrepareNames[] = {"each", "once"};

// The splits in which every process needs the whole of b.
bool shares_b(Split split) { return split == Split::rows || split == Split::demand; }

template <class Enum, std::size_t Count>
Enum parse_word(const std::string& name, const std::string& text,
                const char* const (&words)[Count]) {
    std::string allowed;
    for (std::size_t i = 0; i < Count; ++i) {
        if (text == words[i]) return static_cast<Enum>(i);
        allowed += std::string(i == 0 ? "" : ", ") + words[i];
    }
    throw BadOptions(name + " must be one of " + allowed + ", not '" + text + "'");
}

// The sizes must be given either as --size or as all of --rows, --inner and --cols.
void set_sizes(Options& options, int size) {
    const bool any = options.rows != 0 || options.inner != 0 || options.cols != 0;
    if (size != 0) {
        if (any) throw BadOptions("give either --size or --rows, --inner and --cols");
        options.rows = options.inner = options.cols = size;
    } else if (options.rows == 0 || options.inner == 0 || options.cols == 0) {
        throw BadOptions("give --size N, or all of --rows, --inner and --cols");
    }
}

void check_together(const Options& options, int processes) {
    if (!fits_mpi_count(options.rows, options.inner) ||
        !fits_mpi_count(options.inner, options.cols) ||
        !fits_mpi_count(options.rows, options.cols))
        throw BadOptions("a matrix may not have more than 2147483647 elements");
    if (options.split == Split::serial && processes != 1)
        throw BadOptions("--split serial runs on 1 process");
    if (options.split == Split::cannon && !is_square(processes))
        throw BadOptions("--split cannon needs a square number of processes (1, 4, 9, ...), not " +
                         std::to_string(processes));
    if (options.check &&
        static_cast<long long>(options.inner) * options.cols > kMaxCheckedTerms)
        throw BadOptions("--check is exact only while inner x cols is at most " +
                         std::to_string(kMaxCheckedTerms));
}

}  // namespace

int parse_number(const std::string& name, const std::string& text, int minimum) {
    int value = 0;
    const char* end = text.data() + text.size();
    const auto [stop, error] = std::from_chars(text.data(), end, value);
    if (error != std::errc() || stop != end || value < minimum)
        throw BadOptions(name + " needs a whole number from " + std::to_string(minimum) +
                         " to 2147483647, not '" + text + "'");
    return value;
}

Options parse_options(const std::vector<std::string>& words, int processes) {
    Options options;
    int size = 0;
    bool has_split = false;
    bool has_prepare = false;
    for (std::size_t i = 0; i < words.size(); ++i) {
        const std::string& name = words[i];
        const auto value = [&]() -> const std::string& {
            if (i + 1 == words.size()) throw BadOptions(name + " needs a value");
            return words[++i];
        };
        if (name == "--check") {
            options.check = true;
        } else if (name == "--csv") {
            options.csv = true;
        } else if (name == "--split") {
            options.split = parse_word<Split>(name, value(), kSplitNames);
            has_split = true;
        } else if (name == "--kernel") {
            options.kernel = parse_word<Kernel>(name, value(), kKernelNames);
        } else if (name == "--prepare") {
            options.prepare = parse_word<Prepare>(name, value(), kPrepareNames);
            has_prepare = true;
        } else if (name == "--size") {
            size = parse_number(name, value(), 1);
        } else if (name == "--rows") {
            options.rows = parse_number(name, value(), 1);
        } else if (name == "--inner") {
            options.inner = parse_number(name, value(), 1);
        } else if (name == "--cols") {
            options.cols = parse_number(name, value(), 1);
        } else if (name == "--seed") {
            options.seed = static_cast<std::uint64_t>(parse_number(name, value(), 0));
        } else if (name == "--warmup") {
            options.warmup = parse_number(name, value(), 0);
        } else if (name == "--repeat") {
            options.repeat = parse_number(name, value(), 1);
        } else {
            throw BadOptions("unknown option '" + name + "'");
        }
    }
    if (!has_split) throw BadOptions("--split is required: serial, rows, demand, summa or cannon");
    if (has_prepare && !shares_b(options.split))
        throw BadOptions("--prepare is for --split rows and demand only");
    set_sizes(options, size);
    check_together(options, processes);
    return options;
}

const char* split_name(Split split) { return kSplitNames[static_cast<int>(split)]; }

const char* kernel_name(Kernel kernel) { return kKernelNames[static_cast<int>(kernel)]; }

const char* prepare_name(const Options& options) {
    return shares_b(options.split) ? kPrepareNames[static_cast<int>(options.prepare)] : "-";
}
