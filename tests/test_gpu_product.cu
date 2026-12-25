// From the project root, with CUDA and Boost:
//   c++ -std=c++17 -O2 -Iinclude -c src/matmul.cpp -o /tmp/ozaki-matmul.o
//   nvcc -std=c++17 -arch=sm_80 -Iinclude -Isrc/cuda tests/test_gpu_product.cu /tmp/ozaki-matmul.o -lcublas -o /tmp/test-gpu-product
// For a CPU-only check of layout and reference arithmetic:
//   c++ -std=c++17 -DOZAKI_VIEWS_HOST_ONLY -Iinclude -Isrc/cuda -x c++ tests/test_gpu_product.cu -x none /tmp/ozaki-matmul.o -o /tmp/test-views
#ifdef OZAKI_VIEWS_HOST_ONLY
#include "gpu_product_layout.hpp"
#else
#include "gpu_product.cuh"
#endif

#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
using ozaki::MatrixOp;
using ozbench::DeviceMatrixView;
using ozbench::detail::ProductInput;
#ifndef OZAKI_VIEWS_HOST_ONLY
using ozbench::detail::Buffer;
using ozbench::detail::cuda_check;
#endif
using Matrix = std::vector<double>;

struct Operand {
    Matrix compact;
    Matrix pitched;
    std::size_t stride;

    Operand(const Matrix& source, int rows, int cols, MatrixOp op, int pad)
        : compact(source.size()), stride((op == MatrixOp::normal ? cols : rows) + pad) {
        const int height = op == MatrixOp::normal ? rows : cols;
        pitched.assign(height * stride, std::numeric_limits<double>::quiet_NaN());
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < cols; ++j) {
                const int r = op == MatrixOp::normal ? i : j;
                const int c = op == MatrixOp::normal ? j : i;
                const double value = source[i * cols + j];
                pitched[r * stride + c] = compact[r * (stride - pad) + c] = value;
            }
        }
    }
};

void check_layout(const Operand& operand, MatrixOp op, int rows, int k, bool right,
                  const Matrix& original) {
    ProductInput input({operand.pitched.data(), operand.stride, op}, rows, k, right);
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < k; ++j) {
            const auto index = input.transpose ? j * operand.stride + i : i * operand.stride + j;
            if (operand.pitched.at(index) != original.at(right ? j * rows + i : i * k + j))
                throw std::logic_error("incorrect logical input orientation");
            if (input.packed() && index != std::size_t(i * k + j))
                throw std::logic_error("unpacked matrix passed to contiguous fast path");
        }
    }
    if (!input.transpose && operand.stride == std::size_t(k) && !input.packed())
        throw std::logic_error("compact operand unnecessarily copied");
}

#ifndef OZAKI_VIEWS_HOST_ONLY
DeviceMatrixView upload(const Operand& source, MatrixOp op, Buffer<double>& buffer) {
    buffer.reserve(source.pitched.size());
    cuda_check(cudaMemcpy(buffer.value, source.pitched.data(), source.pitched.size() * sizeof(double),
                          cudaMemcpyHostToDevice), "upload strided input");
    return {buffer.value, source.stride, op};
}
#endif

int check_shape(int m, int n, int k) {
    Matrix a(m * k), b(k * n);
    for (int i = 0; i < m * k; ++i) a[i] = (i % 19 - 9) / 7.0;
    for (int i = 0; i < k * n; ++i) b[i] = (i % 23 - 11) / 3.0;
    if (k > 1) a[1] = std::numeric_limits<double>::denorm_min();
    const auto expected = ozaki::reference_gemm(MatrixOp::normal, MatrixOp::normal,
                                                 m, n, k, 1, a, b, 0);
#ifndef OZAKI_VIEWS_HOST_ONLY
    ozbench::GpuProduct product(m, n, k);
    Buffer<double> left, right, out;
    out.reserve(expected.size());
#endif
    int checked = 0;
    for (auto op_a : {MatrixOp::normal, MatrixOp::transpose}) {
        for (auto op_b : {MatrixOp::normal, MatrixOp::transpose}) {
            for (int pad_a : {0, 3}) {
                for (int pad_b : {0, 5}) {
                    Operand x(a, m, k, op_a, pad_a), y(b, k, n, op_b, pad_b);
                    check_layout(x, op_a, m, k, false, a);
                    check_layout(y, op_b, n, k, true, b);
#ifdef OZAKI_VIEWS_HOST_ONLY
                    const auto result = ozaki::reference_gemm(op_a, op_b, m, n, k, 1,
                                                               x.compact, y.compact, 0);
#else
                    const auto av = upload(x, op_a, left);
                    const auto bv = upload(y, op_b, right);
                    Matrix result(expected.size());
                    cuda_check(cudaMemset(out.value, 0xff, result.size() * sizeof(double)), "poison output");
#ifdef OZAKI_ENABLE_ADAPTIVE_SELECTOR
                    product.run(ozbench::Method::automatic_joint, av, bv, out.value);
#else
                    product.run(ozbench::Method::group32, av, bv, out.value);
#endif
                    cuda_check(cudaMemcpy(result.data(), out.value, result.size() * sizeof(double),
                                          cudaMemcpyDeviceToHost), "read product");
#endif
                    if (std::memcmp(result.data(), expected.data(), expected.size() * sizeof(double)))
                        throw std::logic_error("product differs from once-rounded CPU oracle");
                    checked += int(expected.size());
                }
            }
        }
    }
    return checked;
}

void check_invalid_inputs() {
    const double x = 1.;
    for (auto view : {DeviceMatrixView{nullptr, 3}, DeviceMatrixView{&x, 2},
                      DeviceMatrixView{&x, 1, MatrixOp::transpose},
                      DeviceMatrixView{&x, 3, static_cast<MatrixOp>(2)}}) {
        try {
            ProductInput input(view, 2, 3, false);
        } catch (const std::invalid_argument&) {
            continue;
        }
        throw std::logic_error("invalid view accepted");
    }
    try {
        ProductInput input({&x, std::numeric_limits<std::size_t>::max()}, 2, 3, false);
    } catch (const std::length_error&) {
        return;
    }
    throw std::logic_error("overflowing row stride accepted");
}
}  // namespace

int main() {
    check_invalid_inputs();
    const int count = check_shape(35, 13, 39) + check_shape(1, 33, 7) + check_shape(3, 4, 1);
#ifdef OZAKI_VIEWS_HOST_ONLY
    std::cout << "CPU layout and reference checks only: ";
#else
    std::cout << "GPU product vs CPU reference: ";
#endif
    std::cout << count << " entries, NN/NT/TN/TT with and without padding\n";
}
