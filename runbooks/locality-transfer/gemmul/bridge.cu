#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <gemmul8.hpp>

#include <cstdio>
#include <exception>
#include <stdexcept>

namespace {
void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template <class T> struct Buffer {
    T* data = nullptr;
    size_t capacity = 0;

    void reserve(size_t count) {
        if (count <= capacity) return;
        if (data) {
            check(cudaFree(data));
            capacity = 0;
            data = nullptr;
        }
        check(cudaMalloc(&data, count * sizeof(T)));
        capacity = count;
    }

    ~Buffer() {
        if (data) cudaFree(data);
    }
};

struct Workspace {
    Buffer<double> a, bt, c;
    Buffer<unsigned char> scratch;
    cublasHandle_t handle = nullptr;

    Workspace() {
        if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("cublasCreate failed");
    }
    ~Workspace() {
        gemmul8::clear_config(handle);
        cublasDestroy(handle);
    }
};
}  // namespace

// Inputs A[m,k] and BT[n,k], output C[m,n], all dense row-major host buffers.
// 0 and 1 select q20 fast/accurate, 2 and 3 select q15 fast/accurate.
extern "C" int compute(int m, int n, int k, const double* a, const double* bt,
                       double* c, int mode) {
    if (!a || !bt || !c || m <= 0 || n <= 0 || k <= 0 || k > 131072 ||
        mode < 0 || mode > 3)
        return 1;
    try {
        thread_local Workspace w;
        const int moduli = mode < 2 ? 20 : 15;
        const bool fast = mode == 0 || mode == 2;
        const size_t size_a = size_t(m) * k;
        const size_t size_bt = size_t(n) * k;
        const size_t size_c = size_t(m) * n;
        w.a.reserve(size_a);
        w.bt.reserve(size_bt);
        w.c.reserve(size_c);
        check(cudaMemcpy(w.a.data, a, size_a * sizeof(double), cudaMemcpyHostToDevice));
        check(cudaMemcpy(w.bt.data, bt, size_bt * sizeof(double), cudaMemcpyHostToDevice));

        // Column-major C^T = B^T A^T. GEMMul8 internally pads its INT8 operands.
        const double one = 1.0, zero = 0.0;
        const auto run = [&](void* scratch) {
            return gemmul8::gemm<gemmul8::Backend::INT8>(
                w.handle, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k,
                &one, w.bt.data, k, w.a.data, k, &zero, w.c.data, n,
                moduli, fast, scratch);
        };
        const size_t bytes = static_cast<size_t>(run(nullptr).at(0));
        if (!bytes) throw std::runtime_error("invalid GEMMul8 workspace size");
        w.scratch.reserve(bytes);
        run(w.scratch.data);
        check(cudaGetLastError());
        check(cudaMemcpy(c, w.c.data, size_c * sizeof(double), cudaMemcpyDeviceToHost));
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "GEMMul8: %s\n", e.what());
    } catch (...) {
        std::fprintf(stderr, "GEMMul8: unexpected exception\n");
    }
    return 2;
}
