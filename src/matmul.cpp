#include "matmul.hpp"
#include "reference_gemm.hpp"
#include "residue.hpp"

#include <algorithm>
#include <limits>
#include <map>
#include <stdexcept>

namespace ozaki {
namespace {

std::size_t area(std::size_t rows, std::size_t columns) {
    if (columns && rows > std::numeric_limits<std::size_t>::max() / columns)
        throw std::length_error("matrix shape exceeds the address space");
    return rows * columns;
}

struct Group {
    int max_bits = 0;
    std::vector<std::size_t> indices;
};

struct Operand {
    std::vector<residue::Row> vectors;
    std::map<unsigned, Group> groups;
};

Operand prepare(const std::vector<double>& data, std::size_t count,
                std::size_t k, std::size_t between, std::size_t stride,
                unsigned bin_width) {
    Operand side;
    side.vectors.resize(count);
    for (std::size_t i = 0; i < count; ++i) {
        const int bits = residue::width(data.data() + between * i, k, stride);
        const unsigned bucket = bin_width && bits > 0
            ? 1 + (static_cast<unsigned>(bits) - 1) / bin_width : 0;
        auto& group = side.groups[bucket];
        group.max_bits = std::max(group.max_bits, bits);
        group.indices.push_back(i);
    }
    return side;
}

// A row can meet several column groups. Encode it once up to the largest
// finite CRT length it needs. The exact fallback uses the stored integers.
void encode_planes(Operand& side, const Operand& other,
                   const std::vector<double>& data,
                   std::size_t k, std::size_t between, std::size_t stride) {
    for (const auto& entry : side.groups) {
        const auto& group = entry.second;
        int max_count = 0;
        for (const auto& peer : other.groups)
            max_count = std::max(max_count, residue::channels(group.max_bits, peer.second.max_bits, k));
        for (auto index : group.indices)
            side.vectors[index] = residue::encode(data.data() + between * index, k, stride, max_count);
    }
}

}  // namespace

std::vector<double> matmul(const std::vector<double>& a, const std::vector<double>& b,
                           std::size_t m, std::size_t n, std::size_t k, unsigned bin_width) {
    if (a.size() != area(m, k) || b.size() != area(k, n))
        throw std::invalid_argument("row-major operands do not match the matrix shape");
    std::vector<double> output(area(m, n), 0.0);
    if (output.empty() || k == 0) return output;

    auto left = prepare(a, m, k, k, 1, bin_width);
    auto right = prepare(b, n, k, 1, n, bin_width);
    encode_planes(left, right, a, k, k, 1);
    encode_planes(right, left, b, k, 1, n);
    for (const auto& rows : left.groups) {
        for (const auto& cols : right.groups) {
            int count = residue::channels(rows.second.max_bits, cols.second.max_bits, k);
            for (auto i : rows.second.indices)
                for (auto j : cols.second.indices)
                    output[i*n+j] = residue::dot(left.vectors[i], right.vectors[j], count);
        }
    }
    return output;
}

std::vector<double> reference_gemm(MatrixOp op_a, MatrixOp op_b,
                                   std::size_t m, std::size_t n, std::size_t k,
                                   double alpha, const std::vector<double>& a,
                                   const std::vector<double>& b,
                                   double beta, const std::vector<double>& c) {
    for (const auto op : {op_a, op_b}) {
        if (op != MatrixOp::normal && op != MatrixOp::transpose)
            throw std::invalid_argument("invalid matrix operation");
    }
    const auto size = area(m, n);
    const auto scale_ab = exact::decompose(alpha);
    const auto scale_c = exact::decompose(beta);
    if (a.size() != area(m, k) || b.size() != area(k, n) ||
        ((scale_c.significand || !c.empty()) && c.size() != size))
        throw std::invalid_argument("row-major operands do not match the GEMM shape");
    std::vector<double> output(size);
    if (output.empty()) return output;

    // Every finite binary64 number is a multiple of 2^-1074. Accumulate
    // AB at 2^-2148 and the final, scaled update at 2^-3222. Multiplying
    // the integer sum by alpha preserves cancellation and avoids rounding
    // even when the unscaled dot would overflow or underflow in binary64.
    constexpr int unit = std::numeric_limits<double>::min_exponent -
                         std::numeric_limits<double>::digits;
    const std::size_t a_row = op_a == MatrixOp::normal ? k : 1;
    const std::size_t a_step = op_a == MatrixOp::normal ? 1 : m;
    const std::size_t b_col = op_b == MatrixOp::normal ? 1 : k;
    const std::size_t b_step = op_b == MatrixOp::normal ? n : 1;
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            exact::cpp_int sum = 0;
            for (std::size_t h = 0; h < k; ++h) {
                const auto x = exact::decompose(a[i * a_row + h * a_step]);
                const auto y = exact::decompose(b[j * b_col + h * b_step]);
                const exact::cpp_int product = exact::cpp_int(x.significand) * y.significand;
                sum += product << (x.exponent + y.exponent - 2 * unit);
            }
            sum *= scale_ab.significand;
            sum <<= scale_ab.exponent - unit;
            const std::size_t index = i * n + j;
            if (scale_c.significand) {
                const auto z = exact::decompose(c[index]);
                const exact::cpp_int term = exact::cpp_int(scale_c.significand) * z.significand;
                sum += term << (scale_c.exponent + z.exponent - 3 * unit);
            }
            output[index] = exact::round_binary(sum, 3 * unit);
        }
    }
    return output;
}

}  // namespace ozaki
