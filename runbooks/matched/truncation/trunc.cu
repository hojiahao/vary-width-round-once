// Diagnostic for the two frozen 8192-square operands only. Reuses the
// benchmark's resident buffers, direct CRT, and exact wide fallback.
#include "selector_trial.cu"

namespace trunc_probe {
constexpr int n = 8192;
constexpr int q = 20;
constexpr int cap = 69;
constexpr unsigned entries = n * n;
constexpr unsigned threads = 256;
using ozgpu::DirectFixed;

struct Side {
    Buffer<int> width, scale;
    Buffer<double> head;
    Buffer<double2> norms;
    Side() {
        width.reserve(n);
        scale.reserve(n);
        head.reserve(entries);
        norms.reserve(n);
    }
};

struct Work {
    Side left, right;
    Buffer<int> zero, planes;
    Buffer<signed char> a, b;
    Buffer<unsigned> queue, count;
    ozbench::detail::BlasHandle blas;
    Work() {
        zero.reserve(n);
        cuda_check(cudaMemset(zero.value, 0, sizeof(int)*n), "zero integer exponents");
        planes.reserve(size_t(q)*entries);
        a.reserve(size_t(q)*entries);
        b.reserve(size_t(q)*entries);
        queue.reserve(entries);
        count.reserve(1);
    }
};

// Domain check runs once before any timed call. Every nonzero has exponent
// in [-256,255], so power-of-two rescaling is exact and stays normal.
__global__ void check_input(const double* a, const double* b, unsigned* bad) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    for (int side = 0; side < 2; ++side) {
        double x = side ? b[i] : a[i];
        unsigned long long u = __double_as_longlong(x) & 0x7fffffffffffffffULL;
        if (u && ((u >> 52) < 767 || (u >> 52) > 1278)) atomicExch(bad, 1u);
    }
}

template<bool certify>
__global__ void truncate_side(const double* src, const int* widths, int* scales,
                              double* head, double2* norms) {
    const int row = blockIdx.x, lane = threadIdx.x;
    __shared__ int shift;
    __shared__ double2 buf[threads];
    if (lane == 0) {
        shift = scales[row] + max(0, widths[row] - cap);
        scales[row] = shift;
    }
    __syncthreads();
    const double factor = __longlong_as_double(static_cast<long long>(1023 - shift) << 52);
    double full = 0, tail = 0;
    for (int j = lane; j < n; j += threads) {
        const int idx = row*n+j;
        const double value = __dmul_rn(src[idx], factor);
        const double kept = trunc(value);
        head[idx] = kept;
        if constexpr (certify) {
            const double diff = __dsub_rn(value, kept);
            full = __fma_ru(value, value, full);
            tail = __fma_ru(diff, diff, tail);
        }
    }
    if constexpr (certify) {
        buf[lane] = make_double2(full, tail);
        __syncthreads();
        for (unsigned d = threads/2; d; d >>= 1) {
            if (lane < d) {
                buf[lane].x = __dadd_ru(buf[lane].x, buf[lane+d].x);
                buf[lane].y = __dadd_ru(buf[lane].y, buf[lane+d].y);
            }
            __syncthreads();
        }
        if (!lane) norms[row] = make_double2(__dsqrt_ru(buf[0].x), __dsqrt_ru(buf[0].y));
    }
}

// Extend the direct CRT's unrounded interval on the 2^-122 grid by
// ceil(B * 2^122/P20) on each side. No rounded center enters the test.
__device__ bool endpoints(ozgpu::DirectInterval z, double2 x, double2 y,
                          int exponent, Word& bits) {
    constexpr double upper_ratio = 0x1.c77e21f5b6121p-31;
    const double bound = __dadd_ru(__dmul_ru(x.y, y.x), __dmul_ru(x.x, y.y));
    const double radius = __dmul_ru(bound, upper_ratio);
    if (!(radius >= 0 && radius < 0x1p60)) return false;
    const DirectFixed delta = __double2ull_ru(radius);
    if (z.lower < delta) return false;
    const DirectFixed lo = z.lower - delta;
    const DirectFixed hi = z.lower + z.width + delta;
    constexpr auto unit = ozgpu::direct_unit;
    constexpr auto half = unit / 2;
    const DirectFixed nearest = (lo + half) >> ozgpu::direct_fraction_bits;
    if (lo % unit == half || hi % unit == half ||
        ((hi + half) >> ozgpu::direct_fraction_bits) != nearest) return false;
    const auto center = nearest << ozgpu::direct_fraction_bits;
    if (lo <= center && center <= hi) return false;
    const bool negative = hi < center;
    const auto* product = ozgpu::tables.product[q];
    const auto low = ozgpu::direct_detail::endpoint(
        negative ? center-lo : lo-center, product, 5, exponent, negative);
    const auto high = ozgpu::direct_detail::endpoint(
        negative ? center-hi : hi-center, product, 5, exponent, negative);
    bits = low;
    return low == high;
}

__global__ void decide(const int* planes, const int* sa, const int* sb,
                       const double2* na, const double2* nb, double* result,
                       unsigned* queue, unsigned* count) {
    const unsigned slot = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned i = slot % n, j = slot / n;
    ozgpu::DirectInterval z{};
    for (int t = 0; t < q; ++t) {
        const int p = ozgpu::tables.prime[t];
        int r = planes[size_t(t)*entries+slot] % p;
        if (r < 0) r += p;
        z.add(ozgpu::tables.direct, q, t, p, r);
    }
    Word bits;
    if (endpoints(z, na[i], nb[j], sa[i]+sb[j], bits))
        result[i*n+j] = __longlong_as_double(static_cast<long long>(bits));
    else
        queue[atomicAdd(count, 1u)] = i*n+j;
}

struct Pending {
    const unsigned* queue;
    __device__ int2 indices(size_t id) const {
        unsigned pos = queue[id];
        return make_int2(pos / n, pos % n);
    }
};

template<bool certify>
unsigned run(Product* d, Work& w, Event* marks) {
    auto mark = [&](int i) {
        if (marks) cuda_check(cudaEventRecord(marks[i].value), "stage marker");
    };
    auto& x = w.left;
    auto& y = w.right;
    mark(0);
    cuda_check(ozgpu::scan(d->a.value,n,n,x.width.value,x.scale.value), "scan A");
    cuda_check(ozgpu::scan(d->bt.value,n,n,y.width.value,y.scale.value), "scan B");
    mark(1);
    truncate_side<certify><<<n,threads>>>(d->a.value,x.width.value,x.scale.value,x.head.value,x.norms.value);
    truncate_side<certify><<<n,threads>>>(d->bt.value,y.width.value,y.scale.value,y.head.value,y.norms.value);
    cuda_check(cudaGetLastError(), "truncate");
    mark(2);
    cuda_check(ozgpu::pack(x.head.value,n,w.zero.value,nullptr,n,n,n,q,w.a.value), "pack A");
    cuda_check(ozgpu::pack(y.head.value,n,w.zero.value,nullptr,n,n,n,q,w.b.value), "pack B");
    mark(3);
    const int one = 1, zero = 0;
    ozbench::detail::blas_check(cublasGemmStridedBatchedEx(w.blas.value, CUBLAS_OP_T, CUBLAS_OP_N,
        n,n,n,&one,w.a.value,CUDA_R_8I,n,entries,w.b.value,CUDA_R_8I,n,entries,&zero,
        w.planes.value,CUDA_R_32I,n,entries,q,CUBLAS_COMPUTE_32I,CUBLAS_GEMM_DEFAULT_TENSOR_OP), "q20");
    mark(4);
    unsigned count = 0;
    if constexpr (certify) {
        cuda_check(cudaMemset(w.count.value,0,sizeof(unsigned)), "reset queue");
        decide<<<entries/128,128>>>(w.planes.value,x.scale.value,y.scale.value,x.norms.value,
            y.norms.value,d->result.value,w.queue.value,w.count.value);
        cuda_check(cudaGetLastError(), "CRT and collect");
        cuda_check(cudaMemcpy(&count,w.count.value,sizeof(count),cudaMemcpyDeviceToHost), "queue length");
    } else {
        cuda_check(ozgpu::recover(w.planes.value,n,n,n,n,q,nullptr,nullptr,
            x.scale.value,y.scale.value,d->result.value,n), "rounded truncated control");
    }
    mark(5);
    if (count)
        ozwide::dispatch(d->a.value,d->bt.value,d->result.value,n,n,Pending{w.queue.value},count);
    mark(6);
    cuda_check(cudaDeviceSynchronize(), "finish q20");
    return count;
}

std::unique_ptr<Work> workspace;
} // namespace trunc_probe

EXPORT const char* trunc_init(Product* d) {
    using namespace trunc_probe;
    try {
        if (!engine || d->m != n || d->n != n || d->k != n || d->count != 1024)
            throw std::invalid_argument("expected frozen 8192 input");
        ozgpu::Tables tab{};
        cuda_check(ozgpu::build_tables(tab), "CRT tables");
        if (tab.used[q] != 5 || ozbench::detail::channels(cap,cap,n,tab) > q ||
            ozbench::detail::channels(cap,cap,n,tab) < 1)
            throw std::runtime_error("unsupported CRT basis");
        if (!workspace) workspace = std::make_unique<Work>();
        cuda_check(cudaMemset(d->errors.value,0,sizeof(unsigned)), "clear domain flag");
        check_input<<<entries/threads,threads>>>(d->a.value,d->bt.value,d->errors.value);
        cuda_check(cudaGetLastError(), "check operands");
        unsigned bad;
        cuda_check(cudaMemcpy(&bad,d->errors.value,sizeof(bad),cudaMemcpyDeviceToHost), "read domain");
        if (bad) throw std::domain_error("outside probe exponent range");
        return nullptr;
    } catch (const std::exception& e) {
        message = e.what();
        return message.c_str();
    }
}

EXPORT const char* trunc_run(Product* d, int certified, double* ms, unsigned* stats) {
    using namespace trunc_probe;
    try {
        if (!workspace || d->m != n || d->n != n || d->k != n)
            throw std::invalid_argument("expected initialized probe");
        Event marks[7];
        auto call = [&](Event* m) {
            return certified ? run<true>(d,*workspace,m) : run<false>(d,*workspace,m);
        };
        unsigned warm = call(nullptr);
        cuda_check(cudaMemset(d->result.value,0xff,entries*sizeof(double)), "poison output");
        cuda_check(cudaDeviceSynchronize(), "prepare probe");
        const auto start = std::chrono::steady_clock::now();
        stats[2] = call(marks);
        ms[0] = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        if (warm != stats[2]) throw std::runtime_error("unstable replay count");
        for (int i = 0; i < 6; ++i) {
            float t;
            cuda_check(cudaEventElapsedTime(&t,marks[i].value,marks[i+1].value), "stage time");
            ms[1+i] = t;
        }
        cuda_check(cudaMemset(d->errors.value,0,2*sizeof(unsigned)), "clear counters");
        compare<<<entries/threads,threads>>>(d->result.value,d->reference.value,entries,
            d->witnesses.value,d->count,d->errors.value);
        cuda_check(cudaGetLastError(), "compare");
        cuda_check(cudaMemcpy(stats,d->errors.value,2*sizeof(unsigned),cudaMemcpyDeviceToHost), "errors");
        return nullptr;
    } catch (const std::exception& e) {
        message = e.what();
        return message.c_str();
    }
}

EXPORT void trunc_release() { trunc_probe::workspace.reset(); }
