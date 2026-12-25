#pragma once

#include <cstddef>
#include <vector>

namespace ozaki {

enum class MatrixOp { normal, transpose };

// CPU oracle for RN64(alpha * op(A) * op(B) + beta * C), with one final
// rounding per entry. All operands are finite binary64, stored row-major.
// The logical shapes after applying op are m x k and k x n. C and the
// returned vector have shape m x n. C may be omitted when beta is zero.
std::vector<double> reference_gemm(MatrixOp op_a, MatrixOp op_b,
                                   std::size_t m, std::size_t n, std::size_t k,
                                   double alpha, const std::vector<double>& a,
                                   const std::vector<double>& b,
                                   double beta, const std::vector<double>& c = {});

}  // namespace ozaki
