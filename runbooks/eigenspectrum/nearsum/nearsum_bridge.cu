// Host-to-host product for the two full-application comparison drivers.
#include "gpu_methods.cuh"
#include "ozblas_adapter.hpp"
#include <memory>

namespace {
struct NearSumContext {
    // The resident 8 GiB matches the earlier cuOzBLAS rectangle measurements.
    OzblasNearSum engine{UINT64_C(8) << 30};
    ozbench::detail::Buffer<double> left, right_transposed, output;
};
}

extern "C" const char* run_certified(const double* a, const double* bt, int m, int n, int k,
                                     int method, double* dest, std::uint64_t* stats) {
    static thread_local std::unique_ptr<NearSumContext> current;
    static thread_local std::string error;
    try {
        if (method != -10 || m < 1 || n < 1 || k < 1)
            throw std::invalid_argument("NearSum needs policy -10 and positive dimensions");
        if (!current) current = std::make_unique<NearSumContext>();
        const auto mk = std::size_t(m) * k, nk = std::size_t(n) * k, mn = std::size_t(m) * n;
        auto& context = *current;
        context.left.reserve(mk);
        context.right_transposed.reserve(nk);
        context.output.reserve(mn);
        using ozbench::detail::cuda_check;
        cuda_check(cudaMemcpy(context.left.value, a, mk * sizeof(double), cudaMemcpyHostToDevice), "upload A");
        cuda_check(cudaMemcpy(context.right_transposed.value, bt, nk * sizeof(double), cudaMemcpyHostToDevice),
                   "upload B transpose");
        context.engine.gemm(context.left.value, context.right_transposed.value, context.output.value, m, n, k);
        cuda_check(cudaMemcpy(dest, context.output.value, mn * sizeof(double), cudaMemcpyDeviceToHost), "download C");
        stats[0] = 0; // Numerical bin widths are meaningful only for the local implementation.
        return nullptr;
    } catch (const std::exception& ex) {
        error = ex.what();
        return error.c_str();
    }
}
