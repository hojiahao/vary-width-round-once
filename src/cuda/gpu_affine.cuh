#pragma once

#include "gpu_wide.cuh"
#include "reference_gemm.hpp"

#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace ozaki {
namespace affine_detail {
using Word = unsigned long long;
using Product = unsigned __int128;

// Each triple product is an integer times 2^-3222 with magnitude < 2^3072.
// Even SIZE_MAX terms plus beta*C need at most 6294 + 64 magnitude bits.
constexpr int scale = 3222;
constexpr int words = (6294 + 64 + 31) / 32;

struct Factor {
    Word bits, mantissa;
    int exponent;

    __host__ __device__ explicit Factor(double value) {
#ifdef __CUDA_ARCH__
        bits = static_cast<Word>(__double_as_longlong(value));
        ozwide::decode(bits, mantissa, exponent);
#else
        std::memcpy(&bits, &value, sizeof(bits));
        const auto biased = int((bits >> 52) & 2047);
        mantissa = bits & 0xfffffffffffffULL;
        if (biased) mantissa |= 1ULL << 52;
        exponent = biased ? biased - 1075 : -1074;
#endif
    }
};

// Add value * 2^offset. Consume the partial low word first so that a
// nonzero bit offset cannot discard the high bits of a 117-bit product.
__host__ __device__ inline void accumulate(unsigned* dst, Product value, int offset) {
    int i = offset / 32;
    const int shift = offset % 32;
    if (shift) {
        const unsigned first = static_cast<unsigned>(value) << shift;
        const Word low = Word(dst[i]) + first;
        dst[i++] = static_cast<unsigned>(low);
        value = (value >> (32 - shift)) + (low >> 32);
    }
    while (value) {
        value += dst[i];
        dst[i++] = static_cast<unsigned>(value);
        value >>= 32;
    }
}

__host__ __device__ inline Word finish(unsigned* positive, unsigned* negative) {
    int last = words - 1;
    while (last >= 0 && positive[last] == negative[last]) --last;
    if (last < 0) return 0;
    const bool minus = positive[last] < negative[last];
    const Word sign = Word(minus) << 63;
    unsigned* larger = minus ? negative : positive;
    const unsigned* smaller = minus ? positive : negative;
    Word borrow = 0;
    for (int i = 0; i <= last; ++i) {
        const Word difference = Word(larger[i]) - smaller[i] - borrow;
        larger[i] = static_cast<unsigned>(difference);
        borrow = difference >> 63;
    }
    while (!larger[last]) --last;
#ifdef __CUDA_ARCH__
    const int top = 32 * last + 31 - __clz(larger[last]);
#else
    const int top = 32 * last + 31 - __builtin_clz(larger[last]);
#endif
    const int high = top - scale;
    if (high > 1023) return sign | 0x7ff0000000000000ULL;
    const int dropped = high < -1022 ? scale - 1074 : top - 52;
    Word significant = 0;
    const auto bit = [larger](int i) { return (larger[i / 32] >> (i % 32)) & 1; };
    for (int i = top; i >= dropped; --i)
        significant = (significant << 1) | bit(i);
    const int guard = dropped - 1;
    if (bit(guard)) {
        unsigned sticky = larger[guard / 32] & ((1u << (guard % 32)) - 1);
        for (int i = 0; i < guard / 32 && !sticky; ++i) sticky |= larger[i];
        if (sticky || (significant & 1)) ++significant;
    }
    // The leading bit in significant supplies one exponent unit. Addition
    // also handles carries into the smallest normal or into infinity.
    const Word base = high < -1022 ? 0 : Word(high + 1022) << 52;
    return sign | (base + significant);
}

__host__ __device__ inline double update(std::size_t k, double alpha, const double* a,
                                         std::size_t da, const double* b, std::size_t db,
                                         double beta, double c) {
    unsigned positive[words] = {}, negative[words] = {};
    const Factor multiplier(alpha);
    if (multiplier.mantissa) {
        for (std::size_t h = 0; h < k; ++h) {
            const Factor x(a[h * da]), y(b[h * db]);
            if (!x.mantissa || !y.mantissa) continue;
            unsigned* dst = ((x.bits ^ y.bits ^ multiplier.bits) >> 63) ? negative : positive;
            const int offset = x.exponent + y.exponent + multiplier.exponent + scale;
            const Product xy = Product(x.mantissa) * y.mantissa;
            accumulate(dst, Product(Word(xy)) * multiplier.mantissa, offset);
            accumulate(dst, (xy >> 64) * multiplier.mantissa, offset + 64);
        }
    }
    const Factor weight(beta), prior(c);
    if (weight.mantissa && prior.mantissa) {
        unsigned* dst = ((weight.bits ^ prior.bits) >> 63) ? negative : positive;
        accumulate(dst, Product(weight.mantissa) * prior.mantissa,
                   weight.exponent + prior.exponent + scale);
    }
    const Word bits = finish(positive, negative);
    double value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

__host__ __device__ inline double entry(MatrixOp op_a, MatrixOp op_b, std::size_t m,
                                        std::size_t n, std::size_t k, double alpha,
                                        const double* a, const double* b, double beta,
                                        const double* c, std::size_t index) {
    const bool ta = op_a == MatrixOp::transpose, tb = op_b == MatrixOp::transpose;
    const std::size_t i = index / n, j = index % n;
    const double* row = k ? a + (ta ? i : i * k) : nullptr;
    const double* col = k ? b + (tb ? j * k : j) : nullptr;
    return update(k, alpha, row, ta ? m : 1, col, tb ? 1 : n, beta, beta == 0.0 ? 0.0 : c[index]);
}

static __global__ void kernel(MatrixOp op_a, MatrixOp op_b, std::size_t m, std::size_t n,
                              std::size_t k, double alpha, const double* a, const double* b,
                              double beta, const double* c, double* output) {
    const std::size_t stride = std::size_t(blockDim.x) * gridDim.x;
    for (std::size_t t = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         t < m * n; t += stride) {
        output[t] = entry(op_a, op_b, m, n, k, alpha, a, b, beta, c, t);
    }
}
}  // namespace affine_detail

// Asynchronous, exact single-rounding backend. Each nonempty row-major
// operand is a contiguous device buffer of finite doubles. C may alias
// output or be omitted when beta=0. A and B must not overlap output.
inline void gpu_affine_gemm(MatrixOp op_a, MatrixOp op_b, std::size_t m, std::size_t n,
                            std::size_t k, double alpha, const double* a, const double* b,
                            double beta, const double* c, double* output, cudaStream_t stream = 0) {
    for (auto op : {op_a, op_b})
        if (op != MatrixOp::normal && op != MatrixOp::transpose)
            throw std::invalid_argument("invalid matrix operation");
    if (!std::isfinite(alpha) || !std::isfinite(beta))
        throw std::domain_error("GEMM coefficients must be finite");
    constexpr auto capacity = std::numeric_limits<std::size_t>::max() / sizeof(double);
    if ((m && n > capacity / m) || (k && (m > capacity / k || n > capacity / k)))
        throw std::length_error("GEMM shape exceeds the address space");
    if (!m || !n) return;
    if (!output || (k && (!a || !b)) || (beta != 0.0 && !c))
        throw std::invalid_argument("missing GEMM operand");
    constexpr unsigned threads = 64;
    const auto blocks = (m * n + threads - 1) / threads;
    const unsigned grid = blocks > 65535 ? 65535 : static_cast<unsigned>(blocks);
    affine_detail::kernel<<<grid, threads, 0, stream>>>(op_a, op_b, m, n, k, alpha, a, b,
                                                      beta, c, output);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
}  // namespace ozaki
