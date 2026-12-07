#pragma once
#include <cuozblas.h>
#include <cuda_runtime.h>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <limits>
#include <stdexcept>

class OzblasNearSum {
    cuozblasHandle_t handle_{};
    static std::uint64_t configured_workspace() {
        const char* text = std::getenv("OZBLAS_WORKSPACE_MIB");
        if (!text) return UINT64_C(1) << 30;
        const char* end = text + std::strlen(text);
        std::uint64_t mib = 0;
        auto result = std::from_chars(text, end, mib);
        if (result.ec != std::errc() || result.ptr != end || !mib ||
            mib > (std::numeric_limits<std::uint64_t>::max() >> 20))
            throw std::invalid_argument("OZBLAS_WORKSPACE_MIB must be a positive integer");
        return mib << 20;
    }
public:
    explicit OzblasNearSum(std::uint64_t workspace = configured_workspace()) {
        cuozblasCreate(&handle_, workspace);
        handle_.reproModeFlag = 1;
        handle_.fastModeFlag = 0;
        handle_.sumModeFlag = 1;
        handle_.useBatchedGemmFlag = 1;
    }
    OzblasNearSum(const OzblasNearSum&) = delete;
    OzblasNearSum& operator=(const OzblasNearSum&) = delete;
    ~OzblasNearSum() { cuozblasDestroy(&handle_); }

    void gemm(const double* a_rows, const double* b_cols, double* c_rows,
              int m, int n, int k) {
        // The upstream epilogue multiplies old C by beta even when beta=0.
        // Initialize it so an arbitrary old NaN cannot contaminate new output.
        if (cudaMemset(c_rows, 0, std::size_t(m)*n*sizeof(double)) != cudaSuccess)
            throw std::runtime_error("could not initialize OzBLAS output");
        // Row-major C is a column-major transpose, C^T = B^T A^T.
        const int status = cuozblasRgemm<double,double>(&handle_, 'T', 'N', n, m, k,
                            1.0, b_cols, k, a_rows, k, 0.0, c_rows, n);
        if (status != 0 || cudaPeekAtLastError() != cudaSuccess)
            throw std::runtime_error("cuOzBLAS NearSum GEMM failed");
    }
};
