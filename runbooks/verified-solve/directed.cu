// Correctly rounded dot products alone cannot enclose I - R*A. Only the two
// exact epilogues in directed.py support two directed outputs per entry.
#if OZAKI_ENABLE_DIRECT_CRT || OZAKI_TILED_WIDE || defined(OZAKI_ENABLE_INTERVAL_FILTER)
#error "A nearest-only path was enabled in the directed solver."
#endif
#include "gpu_methods.cuh"

extern "C" const char* directed_certificate(int n, const double* inverse,
                                             const double* transposed, double* bounds) {
    using ozbench::detail::Buffer;
    using ozbench::detail::cuda_check;
    using ozbench::Method;
    const auto entries = static_cast<std::size_t>(n) * n;
    Buffer<double> r, at, endpoints;
    r.reserve(entries);
    at.reserve(entries);
    endpoints.reserve(2 * entries);
    cuda_check(cudaMemcpy(r.value, inverse, entries * sizeof(double), cudaMemcpyHostToDevice),
               "upload inverse");
    cuda_check(cudaMemcpy(at.value, transposed, entries * sizeof(double), cudaMemcpyHostToDevice),
               "upload A transpose");
    ozbench::GpuMethods gemm(n, n, n);
    gemm.run(Method::automatic_joint, r.value, at.value, endpoints.value);
    cuda_check(cudaMemcpy(bounds, endpoints.value, 2 * entries * sizeof(double),
                          cudaMemcpyDeviceToHost), "download I - R*A");
    switch (gemm.selected()) {
        case Method::global: return "uniform";
        case Method::group8: return "group8";
        case Method::group32: return "group32";
        case Method::automatic_joint: return "joint";
        default: throw std::logic_error("unexpected adaptive plan");
    }
}
