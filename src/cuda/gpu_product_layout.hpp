#pragma once

#include "reference_gemm.hpp"
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace ozbench {

// The stride is the distance in doubles between *stored* rows, before op.
// The caller owns the storage and may supply the first element of a submatrix.
struct DeviceMatrixView {
    const double* data;
    std::size_t row_stride;
    ozaki::MatrixOp op = ozaki::MatrixOp::normal;
};

namespace detail {

// GpuMethods consumes rows of op(A) and rows of op(B)^T.
struct ProductInput {
    DeviceMatrixView view;
    int rows;
    int k;
    bool transpose;

    ProductInput(DeviceMatrixView input, int vectors, int inner, bool right)
        : view(input), rows(vectors), k(inner),
          transpose((view.op == ozaki::MatrixOp::transpose) != right) {
        if (!view.data || (view.op != ozaki::MatrixOp::normal && view.op != ozaki::MatrixOp::transpose))
            throw std::invalid_argument("invalid device product input");
        const std::size_t height = transpose ? k : rows;
        const std::size_t width = transpose ? rows : k;
        if (view.row_stride < width)
            throw std::invalid_argument("row stride smaller than stored input width");
        constexpr auto limit = std::numeric_limits<std::size_t>::max() / sizeof(double);
        if (height > 1 && view.row_stride > (limit - width) / (height - 1))
            throw std::length_error("device input span exceeds size_t");
    }

    bool packed() const {
        if (!transpose) return rows == 1 || view.row_stride == std::size_t(k);
        return k == 1 || (rows == 1 && view.row_stride == 1);
    }
};

}  // namespace detail
}  // namespace ozbench
