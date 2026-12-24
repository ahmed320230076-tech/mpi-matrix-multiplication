// The parts that need no second process: splitting, matrices, Freivalds' check, options.
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "check.hpp"
#include "matrix.hpp"
#include "options.hpp"
#include "probe.hpp"
#include "split.hpp"
#include "test_check.hpp"

namespace {

void test_part() {
    for (int n = 0; n <= 40; ++n) {
        for (int parts = 1; parts <= 12; ++parts) {
            int next = 0;
            for (int i = 0; i < parts; ++i) {
                const Part p = part(n, parts, i);
                CHECK(p.first == next);
                CHECK(p.count == n / parts + (i < n % parts ? 1 : 0));
                for (int item = p.first; item < p.end(); ++item)
                    CHECK(owner_of(n, parts, item) == i);
                next = p.end();
            }
            CHECK(next == n);
        }
    }
}

void test_bundle_rows() {
    CHECK(bundle_rows(2048, 4, 1) == 32);
    CHECK(bundle_rows(2048, 8, 8) == 16);
    CHECK(bundle_rows(2048, 3, 8) == 48);  // 42 rounded up
    CHECK(bundle_rows(5, 4, 1) == 1);
    CHECK(bundle_rows(5, 4, 6) == 6);
}

void test_random_matrix() {
    const Matrix a = random_matrix(30, 40, 7);
    CHECK(a.rows == 30 && a.cols == 40 && a.data.size() == 1200);
    bool seen_low = false;
    bool seen_high = false;
    for (double value : a.data) {
        CHECK(value >= -9 && value <= 9 && value == std::floor(value));
        seen_low = seen_low || value == -9;
        seen_high = seen_high || value == 9;
    }
    CHECK(seen_low && seen_high);
    CHECK(random_matrix(30, 40, 7).data == a.data);
    CHECK(random_matrix(30, 40, 8).data != a.data);
    CHECK(fits_mpi_count(46340, 46340));
    CHECK(!fits_mpi_count(46341, 46341));
    bool refused = false;
    try {
        Matrix(100000, 100000);
    } catch (const std::length_error&) {
        refused = true;
    }
    CHECK(refused);
}

void test_random_factors() {
    const Factors one = random_factors(20, 30, 20, 1);
    const Factors two = random_factors(20, 30, 20, 2);
    CHECK(one.a.rows == 20 && one.a.cols == 30 && one.b.rows == 30 && one.b.cols == 20);
    CHECK(one.a.data != two.a.data && one.b.data != two.b.data);  // the seed reaches both
}

// A wrong row passes for at most one value of each entry of x: the range gives the chance.
void test_check_vector() {
    const std::vector<double> x = check_vector(1000, 1);
    CHECK(x.size() == 1000);
    for (double value : x)
        CHECK(value >= 0 && value < (1 << 20) && value == std::floor(value));
    CHECK(*std::max_element(x.begin(), x.end()) >= (1 << 19));
}

void test_freivalds() {
    const int rows = 13;
    const int inner = 11;
    const int cols = 9;
    const Matrix a = random_matrix(rows, inner, 1);
    const Matrix b = random_matrix(inner, cols, 2);
    Matrix c(rows, cols);
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < cols; ++j) {
            double sum = 0;
            for (int k = 0; k < inner; ++k)
                sum += a.data[static_cast<std::size_t>(i * inner + k)] *
                       b.data[static_cast<std::size_t>(k * cols + j)];
            c.data[static_cast<std::size_t>(i * cols + j)] = sum;
        }
    const auto accepted = [&](std::uint64_t seed) {
        return product_is_right(a.data.data(), b.data.data(), c.data.data(), rows, inner, cols,
                                seed);
    };
    for (std::uint64_t seed = 0; seed < 20; ++seed) CHECK(accepted(seed));

    for (double& value : c.data) {
        value += 1;
        CHECK(!accepted(3));
        value -= 1;
    }
    // Two errors that cancel if all entries of x are equal.
    c.data[0] += 1;
    c.data[1] -= 1;
    CHECK(!accepted(3));
    c.data[0] -= 1;
    c.data[1] += 1;
    c.data[5] = std::nan("");
    CHECK(!accepted(3));
}

Options parse(const std::vector<std::string>& words, int processes = 4) {
    return parse_options(words, processes);
}

// True if parsing fails with a message that mentions `about`.
bool refused(const std::vector<std::string>& words, const std::string& about, int processes = 4) {
    try {
        parse(words, processes);
    } catch (const BadOptions& error) {
        return std::string(error.what()).find(about) != std::string::npos;
    }
    return false;
}

void test_options() {
    const Options plain = parse({"--split", "rows", "--size", "100"});
    CHECK(plain.split == Split::rows && plain.kernel == Kernel::packed);
    CHECK(plain.rows == 100 && plain.inner == 100 && plain.cols == 100);
    CHECK(plain.seed == 1 && plain.warmup == 1 && plain.repeat == 3);
    CHECK(!plain.check && !plain.csv);

    const Options full = parse({"--split", "demand", "--kernel", "ordered", "--rows", "2",
                                "--inner", "3", "--cols", "4", "--seed", "5", "--warmup", "0",
                                "--repeat", "6", "--check", "--csv"});
    CHECK(full.split == Split::demand && full.kernel == Kernel::ordered);
    CHECK(full.rows == 2 && full.inner == 3 && full.cols == 4);
    CHECK(full.seed == 5 && full.warmup == 0 && full.repeat == 6);
    CHECK(full.check && full.csv);
    for (const char* name : {"rows", "demand", "summa", "cannon"})
        CHECK(std::string(split_name(parse({"--split", name, "--size", "8"}).split)) == name);
    CHECK(parse({"--split", "serial", "--size", "8"}, 1).split == Split::serial);

    CHECK(refused({"--size", "8"}, "--split"));
    CHECK(refused({"--split", "diagonal", "--size", "8"}, "diagonal"));
    CHECK(refused({"--split", "rows", "--size", "8", "--kernel", "fast"}, "fast"));
    CHECK(refused({"--split", "rows", "--size", "0"}, "--size"));
    CHECK(refused({"--split", "rows", "--size", "-3"}, "-3"));
    CHECK(refused({"--split", "rows", "--size", "12x"}, "12x"));
    CHECK(refused({"--split", "rows", "--size", "99999999999"}, "99999999999"));
    CHECK(refused({"--split", "rows", "--size", "8", "--repeat", "0"}, "--repeat"));
    CHECK(refused({"--split", "rows", "--size", "8", "--warmup", "-1"}, "--warmup"));
    CHECK(refused({"--split", "rows", "--size", "8", "--seed", "one"}, "--seed"));
    CHECK(refused({"--split", "rows", "--size"}, "needs a value"));
    CHECK(refused({"--split", "rows"}, "--size"));
    CHECK(refused({"--split", "rows", "--rows", "4", "--cols", "4"}, "--inner"));
    CHECK(refused({"--split", "rows", "--size", "4", "--cols", "4"}, "either"));
    CHECK(refused({"--split", "rows", "--size", "4", "--fast"}, "--fast"));
    CHECK(refused({"--split", "rows", "--size", "50000"}, "elements"));
    CHECK(refused({"--split", "serial", "--size", "4"}, "serial"));
    CHECK(refused({"--split", "cannon", "--size", "4"}, "square", 8));
    CHECK(refused({"--split", "rows", "--rows", "1", "--inner", "20000", "--cols", "20000",
                   "--check"},
                  "--check"));
    // The limit itself is accepted, one more is not.
    const auto checked = [](long long inner) {
        return std::vector<std::string>{"--split", "rows",    "--rows",
                                        "1",       "--inner", std::to_string(inner),
                                        "--cols",  "1",       "--check"};
    };
    CHECK(parse(checked(kMaxCheckedTerms)).inner == kMaxCheckedTerms);
    CHECK(refused(checked(kMaxCheckedTerms + 1), "--check"));
}

void test_prepare_option() {
    for (const char* split : {"rows", "demand"}) {
        const Options usual = parse({"--split", split, "--size", "8"});
        CHECK(usual.prepare == Prepare::once && std::string(prepare_name(usual)) == "once");
        for (const char* how : {"each", "once"}) {
            const Options chosen = parse({"--split", split, "--size", "8", "--prepare", how});
            CHECK(std::string(prepare_name(chosen)) == how);
            CHECK(chosen.prepare == (std::string(how) == "each" ? Prepare::each : Prepare::once));
        }
    }
    CHECK(std::string(prepare_name(parse({"--split", "summa", "--size", "8"}))) == "-");
    CHECK(refused({"--split", "serial", "--size", "8", "--prepare", "once"}, "--prepare", 1));
    CHECK(refused({"--split", "summa", "--size", "8", "--prepare", "each"}, "--prepare"));
    CHECK(refused({"--split", "cannon", "--size", "8", "--prepare", "once"}, "--prepare"));
    CHECK(refused({"--prepare", "once", "--split", "cannon", "--size", "8"}, "--prepare"));
    CHECK(refused({"--split", "rows", "--size", "8", "--prepare", "twice"}, "twice"));
    CHECK(refused({"--split", "rows", "--size", "8", "--prepare"}, "needs a value"));
}

void test_probe_arithmetic() {
    // All processes together: the work of one 2048 x 2048 product.
    CHECK(cached_products(1) == 4096);
    CHECK(cached_products(4) == 1024);
    CHECK(cached_products(3) == 1365);
    for (int p = 1; p <= 8; ++p) {
        const double total = 1.0 * p * cached_products(p) * kCachedSize * kCachedSize * kCachedSize;
        CHECK(total > 0.999 * 2048.0 * 2048.0 * 2048.0 && total <= 2048.0 * 2048.0 * 2048.0);
    }
    CHECK(gflops(1000, 500, 100, 4, 2.0) == 0.2);
    CHECK(gflops(2048, 2048, 2048, 1, 1.0) == 17.179869184);
}

}  // namespace

int main() {
    test_part();
    test_bundle_rows();
    test_random_matrix();
    test_random_factors();
    test_check_vector();
    test_freivalds();
    test_options();
    test_prepare_option();
    test_probe_arithmetic();
    return failures == 0 ? 0 : 1;
}
