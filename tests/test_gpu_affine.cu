#include "gpu_affine.cuh"

#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Matrix = std::vector<double>;
using ozaki::MatrixOp;

void check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

struct Buffer {
    double* data = nullptr;

    explicit Buffer(const Matrix& values) {
        if (values.empty()) return;
        const auto bytes = values.size() * sizeof(double);
        check(cudaMalloc(&data, bytes));
        check(cudaMemcpy(data, values.data(), bytes, cudaMemcpyHostToDevice));
    }
    ~Buffer() { cudaFree(data); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

std::size_t compare_case(bool host_only, std::size_t m, std::size_t n, std::size_t k,
                         double alpha, const Matrix& a, const Matrix& b, double beta,
                         const Matrix& c) {
    std::size_t checks = 0;
    for (auto left : {MatrixOp::normal, MatrixOp::transpose}) {
        for (auto right : {MatrixOp::normal, MatrixOp::transpose}) {
            const auto expected = ozaki::reference_gemm(left, right, m, n, k, alpha, a, b, beta, c);
            Matrix result(m * n);
            if (host_only) {
                for (std::size_t i = 0; i < result.size(); ++i)
                    result[i] = ozaki::affine_detail::entry(left, right, m, n, k, alpha,
                                                           a.data(), b.data(), beta, c.data(), i);
            } else {
                Buffer x(a), y(b), z(c.empty() ? result : c);
                ozaki::gpu_affine_gemm(left, right, m, n, k, alpha, x.data, y.data, beta,
                                       c.empty() ? nullptr : z.data, z.data);
                check(cudaMemcpy(result.data(), z.data, result.size() * sizeof(double),
                                 cudaMemcpyDeviceToHost));
            }
            for (std::size_t i = 0; i < result.size(); ++i) {
                if (std::memcmp(&result[i], &expected[i], sizeof(double))) {
                    std::cerr << "k=" << k << " index=" << i << " got=" << std::hexfloat
                              << result[i] << " expected=" << expected[i] << '\n';
                    throw std::runtime_error("incorrect single-rounding update");
                }
                ++checks;
            }
        }
    }
    return checks;
}
}  // namespace

int main(int argc, char** argv) {
    const bool host_only = argc == 2 && std::string(argv[1]) == "--host-only";
    if (!host_only && argc != 1) return 2;
    const auto compare = [host_only](std::size_t m, std::size_t n, std::size_t k, double alpha,
                                     const Matrix& a, const Matrix& b, double beta, const Matrix& c) {
        return compare_case(host_only, m, n, k, alpha, a, b, beta, c);
    };
    const double tiny = 0x1p-1074, huge = 0x1.fffffffffffffp1023;
    std::size_t checks = 0;
    checks += compare(1, 1, 2, 1, {1, 0x1p-53}, {1, 1}, -1, {1});
    checks += compare(1, 1, 1, 0.5, {huge}, {2}, 0, {});
    checks += compare(1, 1, 1, 3, {tiny}, {0.5}, 0, {});
    checks += compare(1, 1, 1, 1, {-tiny}, {0.5}, 0, {});
    checks += compare(1, 1, 1, 2, {huge}, {1}, -2, {huge});
    checks += compare(1, 1, 1, 1, {-1}, {1}, 1 + 0x1p-52, {1 - 0x1p-52});
    checks += compare(1, 1, 1, 0, {huge}, {huge}, 2, {1});
    checks += compare(1, 2, 0, -3, {}, {}, -0.5, {tiny, huge});
    checks += compare(1, 1, 3, huge, {huge, -huge, tiny}, {huge, huge, 1}, 0, {});
    checks += compare(1, 1, 1, tiny, {tiny}, {tiny}, 0.5, {tiny});
    checks += compare(1, 1, 1, -tiny, {tiny}, {tiny}, 0.5, {tiny});
    checks += compare(1, 1, 257, huge, Matrix(257, huge), Matrix(257, huge), 0, {});
    ozaki::gpu_affine_gemm(MatrixOp::normal, MatrixOp::normal, 0, 2, 3,
                           0, nullptr, nullptr, 0, nullptr, nullptr);

    std::mt19937_64 random(0xa170ce);
    constexpr std::size_t m = 9, n = 11;
    for (unsigned trial = 0; trial < 64; ++trial) {
        const auto sample = [&] {
            auto bits = random() & 0x800fffffffffffffULL;
            const auto exponent = trial % 2 ? random() % 2047 : 1016 + random() % 15;
            bits |= exponent << 52;
            double value;
            std::memcpy(&value, &bits, sizeof(value));
            return value;
        };
        const auto k = 1 + random() % 33;
        Matrix a(m * k), b(k * n), c(m * n);
        for (auto* matrix : {&a, &b, &c})
            for (double& value : *matrix) value = sample();
        const double alpha = sample(), beta = sample();
        checks += compare(m, n, k, alpha, a, b, beta, c);
    }
    std::cout << "backend=" << (host_only ? "host" : "cuda")
              << " seed=0xa170ce layouts=NN,NT,TN,TT oracle=reference_gemm checked=" << checks
              << " mismatches=0\n";
}
