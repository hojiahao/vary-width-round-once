#pragma once

#include "gpu_methods.cuh"
#include "gpu_product_layout.hpp"

namespace ozbench {
namespace detail {

// Transpose K x rows to rows x K. Both the load and the store visit contiguous
// words within each warp. The extra shared column breaks the column stride.
static __global__ void transpose_product_input(const double* source, std::size_t stride,
                                               double* dest, int rows, int k) {
    __shared__ double tile[32][33];
    const std::size_t col = 32ull * blockIdx.x;
    for (std::size_t row = 32ull * blockIdx.y; row < rows; row += 32ull * gridDim.y) {
        for (int i = threadIdx.y; i < 32; i += 8) {
            if (col + i < k && row + threadIdx.x < rows)
                tile[i][threadIdx.x] = source[(col + i) * stride + row + threadIdx.x];
        }
        __syncthreads();
        for (int i = threadIdx.y; i < 32; i += 8) {
            if (row + i < rows && col + threadIdx.x < k)
                dest[(row + i) * k + col + threadIdx.x] = tile[threadIdx.x][i];
        }
        __syncthreads();
    }
}

inline const double* pack_product_input(const ProductInput& input, Buffer<double>& storage) {
    const auto& view = input.view;
    if (input.packed()) return view.data;
    storage.reserve(std::size_t(input.rows) * input.k);
    if (input.transpose) {
        const dim3 grid((unsigned(input.k) + 31) / 32,
                        std::min(65535u, (unsigned(input.rows) + 31) / 32));
        transpose_product_input<<<grid, dim3(32, 8)>>>(view.data, view.row_stride, storage.value,
                                                       input.rows, input.k);
        cuda_check(cudaGetLastError(), "transpose product input");
    } else {
        const std::size_t width = input.k * sizeof(double);
        cuda_check(cudaMemcpy2DAsync(storage.value, width, view.data, view.row_stride * sizeof(double),
                                     width, input.rows, cudaMemcpyDeviceToDevice),
                   "compact product input");
    }
    return storage.value;
}

}  // namespace detail

// Row-major product only (alpha=1, beta=0), with positive logical dimensions.
// Use ozaki::reference_gemm on CPU for the full once-rounded scaled update.
// For example, multiplying compact A and B without transposing either:
//   GpuProduct product(m, n, k);
//   product.run(Method::group32, {a, size_t(k)}, {b, size_t(n)}, out);
// out is a distinct, contiguous m x n device allocation. As in GpuMethods,
// inputs are finite and ready on the default stream. Storage is reused across
// calls, but every invocation reads the current contents of the views.
class GpuProduct {
public:
    GpuProduct(int m, int n, int k, int max_slab_rows = std::numeric_limits<int>::max(),
               int panel_size = 0)
        : m_(m), n_(n), k_(k), methods_(m, n, k, max_slab_rows, panel_size) {}

    void run(Method method, DeviceMatrixView a, DeviceMatrixView b, double* out) {
        if (!out || out == a.data || out == b.data)
            throw std::invalid_argument("expected a distinct product output");
        const detail::ProductInput left(a, m_, k_, false);
        const detail::ProductInput right(b, n_, k_, true);
        const auto* packed_a = detail::pack_product_input(left, a_);
        const auto* packed_bt = detail::pack_product_input(right, bt_);
        methods_.run(method, packed_a, packed_bt, out);
    }

    GpuMethods& methods() { return methods_; }

private:
    int m_, n_, k_;
    GpuMethods methods_;
    detail::Buffer<double> a_, bt_;
};

}  // namespace ozbench
