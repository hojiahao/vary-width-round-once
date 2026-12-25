// Independent short-dot arm. No host-side planning, packing or CRT.
// Build like selector_trial.cu with the same joint CUDA flags.
#include "paired.cu"

#ifndef OZAKI_ENABLE_INTERVAL_FILTER
#error "EFT replay requires the interval form of ozwide::fallback_kernel"
#endif

namespace {
constexpr int tile = 16;

// One thread per output. Both operands arrive by rows, including transposed B.
// Pad the shared-memory pitch for cross-row reads of the right operand.
__global__ void tiled_filter(const double* a, const double* bt, double* out,
                             int m, int n, int k, unsigned* unresolved) {
    __shared__ double left[tile][tile + 1];
    __shared__ double right[tile][tile + 1];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int i = blockIdx.y * tile + ty;
    const int j = blockIdx.x * tile + tx;
    const int b_row = blockIdx.x * tile + ty;
    ozwide::IntervalSum acc;
    for (unsigned start = 0; start < unsigned(k); start += tile) {
        const unsigned h = start + tx;
        left[ty][tx] = i < m && h < unsigned(k) ? a[size_t(i)*k + h] : 0.;
        right[ty][tx] = b_row < n && h < unsigned(k) ? bt[size_t(b_row)*k + h] : 0.;
        __syncthreads();
        #pragma unroll
        for (int t = 0; t < tile; ++t) {
            const double x = left[ty][t], y = right[tx][t];
            const double p = __dmul_rn(x, y);
            acc.combine(p, __fma_rd(x, y, -p), __fma_ru(x, y, -p));
        }
        __syncthreads();
    }
    // As in gpu_wide.cuh, the rounded endpoints must coincide. Both signed
    // zeroes, infinite endpoints, and all NaNs go to the exact accumulator.
    const double lo = __dadd_rn(acc.head, acc.lo);
    const double hi = __dadd_rn(acc.head, acc.hi);
    const bool valid = i < m && j < n;
    const bool certified = isfinite(lo) && lo == hi && lo != 0.;
    if (valid) out[size_t(i)*n + j] = certified ? lo : 0.;
    const unsigned mask = __ballot_sync(0xffffffffu, valid && !certified);
    if (mask && (ty * tile + tx) % 32 == 0) atomicAdd(unresolved, unsigned(__popc(mask)));
}

void run_tiled(Product* d, unsigned size) {
    cuda_check(cudaMemsetAsync(d->errors.value, 0, sizeof(unsigned)), "reset replay count");
    const dim3 grid((unsigned(d->n)+tile-1)/tile, (unsigned(d->m)+tile-1)/tile);
    tiled_filter<<<grid, dim3(tile,tile)>>>(d->a.value, d->bt.value, d->result.value,
                                            d->m, d->n, d->k, d->errors.value);
    cuda_check(cudaGetLastError(), "tiled EFT filter");
    const ozwide::Rectangle schedule{nullptr, nullptr, d->n};
    ozwide::fallback_kernel<<<(size+63ULL)/64,64>>>(d->a.value, d->bt.value, d->result.value,
                                                   d->n, d->k, schedule, size);
    cuda_check(cudaGetLastError(), "exact replay");
    cuda_check(cudaDeviceSynchronize(), "finish tiled product");
}
} // namespace

EXPORT const char* tiled_run(Product* d, double* ms, unsigned* stats) {
    try {
        if (!engine) throw std::logic_error("freeze the uniform reference first");
        if (d->m > 65535 * tile || size_t(d->m)*d->n > std::numeric_limits<int>::max())
            throw std::length_error("tiled trial exceeds supported grid");
        const unsigned size = unsigned(d->m)*d->n;
        run_tiled(d, size);
        cuda_check(cudaMemset(d->result.value, 0xff, size_t(size)*sizeof(double)), "poison output");
        cuda_check(cudaDeviceSynchronize(), "prepare tiled trial");
        const auto start = std::chrono::steady_clock::now();
        run_tiled(d, size);
        *ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();

        // Neither the reference nor a witness enters the timed computation.
        cuda_check(cudaMemcpy(stats+2, d->errors.value, sizeof(unsigned), cudaMemcpyDeviceToHost),
                   "read replay count");
        cuda_check(cudaMemset(d->errors.value, 0, 2*sizeof(unsigned)), "clear checks");
        compare<<<(size+255ULL)/256,256>>>(d->result.value, d->reference.value, size,
                                          d->witnesses.value, d->count, d->errors.value);
        cuda_check(cudaGetLastError(), "check tiled result");
        cuda_check(cudaMemcpy(stats, d->errors.value, 2*sizeof(unsigned), cudaMemcpyDeviceToHost),
                   "read error counts");
        return nullptr;
    } catch (const std::exception& e) {
        message = e.what();
        return message.c_str();
    }
}
