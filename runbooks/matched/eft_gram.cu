// Separate DSO. Keep the original full tiled-EFT arm and matched controls intact.
#include "eft_tiled.cu"

namespace {
__global__ void gram_identity(const double* a, const double* bt, size_t length,
                              unsigned* mismatch) {
    for (size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
         i < length; i += size_t(blockDim.x)*gridDim.x) {
        if (__double_as_longlong(a[i]) != __double_as_longlong(bt[i])) {
            atomicExch(mismatch, 1u);
            return;
        }
    }
}

// Row r paired with row n-1-r has n+1 entries. For odd n the final
// incomplete group contains only the middle row. No square root or LUT.
struct LowerTriangle {
    unsigned n;
    __device__ int2 indices(size_t id) const {
        const unsigned r = unsigned(id)/(n+1);
        const unsigned j = unsigned(id) - r*(n+1);
        if (j <= r) return make_int2(int(r), int(j));
        return make_int2(int(n-1-r), int(j-r-1));
    }
};

__global__ void gram_filter(const double* a, double* out, int n, int k, unsigned* flags) {
    if (blockIdx.x > blockIdx.y || flags[1]) return;
    __shared__ double left[tile][tile + 1], right[tile][tile + 1];
    const int x = threadIdx.x, y = threadIdx.y;
    const int i = blockIdx.y*tile + y, j = blockIdx.x*tile + x;
    const int second = blockIdx.x*tile + y;
    const bool valid = i < n && j <= i;
    ozwide::IntervalSum acc;
    for (unsigned start = 0; start < unsigned(k); start += tile) {
        const unsigned h = start + x;
        left[y][x] = i < n && h < unsigned(k) ? a[size_t(i)*k+h] : 0.;
        right[y][x] = second < n && h < unsigned(k) ? a[size_t(second)*k+h] : 0.;
        __syncthreads();
        if (valid) {
            #pragma unroll
            for (int t = 0; t < tile; ++t) {
                const double u = left[y][t], v = right[x][t], p = __dmul_rn(u, v);
                acc.combine(p, __fma_rd(u,v,-p), __fma_ru(u,v,-p));
            }
        }
        __syncthreads();
    }
    const double lo = __dadd_rn(acc.head, acc.lo), hi = __dadd_rn(acc.head, acc.hi);
    const bool resolved = isfinite(lo) && lo == hi && lo != 0.;
    if (valid) out[size_t(i)*n+j] = resolved ? lo : 0.;
    const unsigned mask = __ballot_sync(0xffffffffu, valid && !resolved);
    if (mask && (y*tile+x)%32 == 0) atomicAdd(flags, unsigned(__popc(mask)));
}

__global__ void mirror_gram(double* out, int n, const unsigned* mismatch) {
    if (blockIdx.x > blockIdx.y || *mismatch) return;
    __shared__ double block[tile][tile+1];
    const int x = threadIdx.x, y = threadIdx.y;
    const int i = blockIdx.y*tile, j = blockIdx.x*tile;
    if (i+y < n && j+x < i+y) block[y][x] = out[size_t(i+y)*n+j+x];
    __syncthreads();
    if (i+x < n && j+y < i+x) out[size_t(j+y)*n+i+x] = block[x][y];
}

void run_gram(Product* d, unsigned size) {
    const unsigned n = unsigned(d->n);
    cuda_check(cudaMemsetAsync(d->errors.value, 0, 2*sizeof(unsigned)), "reset Gram flags");
    const size_t length = size_t(n)*d->k;
    const unsigned blocks = unsigned(std::min<size_t>(65535, (length+255)/256));
    gram_identity<<<blocks,256>>>(d->a.value, d->bt.value, length, d->errors.value+1);
    cuda_check(cudaGetLastError(), "Gram operand equality");
    const dim3 grid((n+tile-1)/tile, (n+tile-1)/tile);
    gram_filter<<<grid,dim3(tile,tile)>>>(d->a.value, d->result.value, d->n, d->k, d->errors.value);
    cuda_check(cudaGetLastError(), "Gram EFT");
    const unsigned lower = (size+n)/2;
    ozwide::fallback_kernel<<<(lower+63ULL)/64,64>>>(
        d->a.value, d->bt.value, d->result.value, d->n, d->k, LowerTriangle{n}, lower);
    cuda_check(cudaGetLastError(), "Gram exact replay");
    mirror_gram<<<grid,dim3(tile,tile)>>>(d->result.value, d->n, d->errors.value+1);
    cuda_check(cudaGetLastError(), "Gram mirror");
    cuda_check(cudaDeviceSynchronize(), "finish Gram");
}
} // namespace

// stats = [witness mismatches, full mismatches, unresolved lower dots, skip reason]
// A non-Gram product never supplies a timing or result to the caller.
EXPORT const char* gram_run(Product* d, double* ms, unsigned* stats) {
    try {
        *ms = 0.;
        std::fill(stats, stats+4, 0u);
        if (d->m != d->n) {
            stats[3] = 1;
            return nullptr;
        }
        if (size_t(d->n)*d->n > std::numeric_limits<int>::max())
            throw std::length_error("Gram trial exceeds supported grid");
        const unsigned size = unsigned(d->n)*d->n;
        // A mismatched warmup leaves all positions untouched. The nonzero
        // poison then makes the exact kernel skip the whole rejected input.
        cuda_check(cudaMemsetAsync(d->result.value, 0xff, size_t(size)*sizeof(double)),
                   "initialize Gram warmup");
        run_gram(d, size);
        cuda_check(cudaMemcpy(stats+3, d->errors.value+1, sizeof(unsigned), cudaMemcpyDeviceToHost),
                   "read identity check");
        if (stats[3]) {
            stats[3] = 2;
            return nullptr;
        }
        if (!engine) throw std::logic_error("freeze the uniform reference first");
        cuda_check(cudaMemset(d->result.value, 0xff, size_t(size)*sizeof(double)), "poison Gram");
        cuda_check(cudaDeviceSynchronize(), "prepare Gram");
        const auto start = std::chrono::steady_clock::now();
        run_gram(d, size);
        *ms = std::chrono::duration<double,std::milli>(
            std::chrono::steady_clock::now() - start).count();
        cuda_check(cudaMemcpy(stats+2, d->errors.value, 2*sizeof(unsigned), cudaMemcpyDeviceToHost),
                   "read Gram counts");
        if (stats[3]) throw std::runtime_error("Gram identity changed during measurement");
        cuda_check(cudaMemset(d->errors.value, 0, 2*sizeof(unsigned)), "clear comparisons");
        compare<<<(size+255ULL)/256,256>>>(d->result.value, d->reference.value, size,
                                          d->witnesses.value, d->count, d->errors.value);
        cuda_check(cudaGetLastError(), "check Gram");
        cuda_check(cudaMemcpy(stats, d->errors.value, 2*sizeof(unsigned), cudaMemcpyDeviceToHost),
                   "read comparisons");
        return nullptr;
    } catch (const std::exception& e) {
        message = e.what();
        return message.c_str();
    }
}
