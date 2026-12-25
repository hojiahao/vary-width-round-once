#include "exact.hpp"
#include "matmul.hpp"
#include "reference_gemm.hpp"

#include <mpfr.h>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>

namespace {
using ozaki::MatrixOp;
using ozaki::reference_gemm;
using Matrix = std::vector<double>;
constexpr auto normal = MatrixOp::normal;
constexpr auto transpose = MatrixOp::transpose;

void check_bits(double value, double expected) {
    if (exact::bits(value) != exact::bits(expected))
        throw std::runtime_error("incorrectly rounded GEMM result");
}

template<class Error, class Function>
void expect_error(Function fn) {
    try {
        fn();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("invalid GEMM argument accepted");
}

void boundaries() {
    const double tiny = std::numeric_limits<double>::denorm_min();
    const double largest = std::numeric_limits<double>::max();
    const double inf = std::numeric_limits<double>::infinity();
    check_bits(reference_gemm(normal, normal, 1, 1, 2, 1, {1, 0x1p-53}, {1, 1}, -1, {1})[0],
               0x1p-53);
    check_bits(reference_gemm(normal, normal, 1, 1, 1, 0.5, {largest}, {2}, 0)[0], largest);
    check_bits(reference_gemm(normal, normal, 1, 1, 1, 3, {tiny}, {0.5}, 0)[0], 2 * tiny);
    check_bits(reference_gemm(normal, normal, 1, 1, 1, 1, {-tiny}, {0.5}, 0)[0], -0.0);
    check_bits(reference_gemm(normal, normal, 1, 1, 1, 2, {largest}, {1}, -2, {largest})[0], 0);
    check_bits(reference_gemm(normal, normal, 1, 1, 1, 1, {-1}, {1},
                              1 + 0x1p-52, {1 - 0x1p-52})[0], -0x1p-104);
    check_bits(reference_gemm(normal, normal, 1, 1, 1, 0, {largest}, {largest}, 2, {1})[0], 2);
    check_bits(reference_gemm(transpose, normal, 1, 1, 0, -3, {}, {}, 2, {largest})[0], inf);
    check_bits(reference_gemm(normal, transpose, 1, 1, 0, 1, {}, {}, -0.5, {tiny})[0], -0.0);
    if (!reference_gemm(transpose, transpose, 0, 1, 2, 1, {}, {1, 2}, 0).empty())
        throw std::runtime_error("expected an empty product");
    expect_error<std::invalid_argument>([] { reference_gemm(normal, normal, 1, 1, 1, 1, {}, {2}, 0); });
    expect_error<std::invalid_argument>([] { reference_gemm(normal, normal, 1, 1, 1, 1, {1}, {2}, 1); });
    expect_error<std::length_error>([] {
        reference_gemm(normal, normal, std::numeric_limits<std::size_t>::max(), 2, 0, 1, {}, {}, 0);
    });
    expect_error<std::domain_error>([&] { reference_gemm(normal, normal, 1, 1, 1, inf, {1}, {1}, 0); });
    expect_error<std::domain_error>([&] { reference_gemm(normal, normal, 1, 1, 1, 1, {1}, {1}, 1, {inf}); });
}

Matrix transposed(const Matrix& a, std::size_t rows, std::size_t columns) {
    Matrix b(a.size());
    for (std::size_t i = 0; i < rows; ++i)
        for (std::size_t j = 0; j < columns; ++j)
            b[j * rows + i] = a[i * columns + j];
    return b;
}

// Three finite binary64 factors span at most 6,294 bits. Check that MPFR
// keeps every intermediate exact, then round once on conversion to double.
void compare_mpfr() {
    std::mt19937_64 rng(0xa170ce);
    mpfr_t x, y, sum;
    mpfr_inits2(6656, x, y, sum, static_cast<mpfr_ptr>(nullptr));
    constexpr std::size_t m = 2, n = 3;
    std::size_t checks = 0;
    for (int trial = 0; trial < 256; ++trial) {
        const auto sample = [&] {
            const auto word = rng();
            const auto exp = trial % 2 ? rng() % 2047 : 1016 + rng() % 15;
            return exact::from_bits((word & ~exact::infinity_bits) | (exp << 52));
        };
        const std::size_t k = 1 + rng() % 12;
        Matrix a(m * k), b(k * n), c(m * n), expected(m * n);
        for (auto* operand : {&a, &b, &c})
            for (double& value : *operand) value = sample();
        const double alpha = sample(), beta = sample();
        for (std::size_t i = 0; i < m; ++i) {
            for (std::size_t j = 0; j < n; ++j) {
                mpfr_set_zero(sum, 1);
                for (std::size_t h = 0; h < k; ++h) {
                    mpfr_set_d(x, a[i * k + h], MPFR_RNDN);
                    mpfr_set_d(y, b[h * n + j], MPFR_RNDN);
                    if (mpfr_fma(sum, x, y, sum, MPFR_RNDN))
                        throw std::runtime_error("inexact MPFR dot");
                }
                mpfr_set_d(x, c[i * n + j], MPFR_RNDN);
                mpfr_set_d(y, beta, MPFR_RNDN);
                if (mpfr_mul_d(sum, sum, alpha, MPFR_RNDN) || mpfr_fma(sum, x, y, sum, MPFR_RNDN))
                    throw std::runtime_error("inexact MPFR update");
                expected[i * n + j] = mpfr_zero_p(sum) ? 0.0 : mpfr_get_d(sum, MPFR_RNDN);
            }
        }
        const auto at = transposed(a, m, k), bt = transposed(b, k, n);
        for (auto op_a : {normal, transpose}) {
            for (auto op_b : {normal, transpose}) {
                const auto output = reference_gemm(op_a, op_b, m, n, k, alpha,
                                                   op_a == normal ? a : at,
                                                   op_b == normal ? b : bt, beta, c);
                for (std::size_t index = 0; index < expected.size(); ++index) {
                    check_bits(output.at(index), expected[index]);
                    ++checks;
                }
            }
        }
        const auto product = ozaki::matmul(a, b, m, n, k, 32);
        const auto reference = reference_gemm(normal, transpose, m, n, k, 1, a, bt, 0);
        for (std::size_t index = 0; index < product.size(); ++index)
            check_bits(product[index], reference.at(index));
    }
    mpfr_clears(x, y, sum, static_cast<mpfr_ptr>(nullptr));
    std::cout << "MPFR " << mpfr_get_version() << " precision=6656 seed=0xa170ce"
              << " layouts=NN,NT,TN,TT checked=" << checks << '\n';
}
}  // namespace

int main() {
    boundaries();
    compare_mpfr();
}
