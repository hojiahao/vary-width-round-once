#pragma once
// Included inside ozbench::detail. Each rectangle has its own truncation
// exponents. Never overwrite the original exponents used on a later rectangle.
namespace repair {
constexpr int threads = 256;

struct Operand {
    Buffer<double> head;
    Buffer<int> shift;
    Buffer<double2> norms;
};

struct Pending {
    const unsigned* queue;
    const int* rows;
    const int* cols;
    unsigned n;
    __device__ int2 indices(std::size_t index) const {
        const unsigned local = queue[index];
        return make_int2(rows[local/n], cols[local%n]);
    }
};

static __global__ void truncate(const double* src, int k, const int* ids, const int* widths,
                                const int* scales, int cap, int* exps, double* head, double2* norms) {
    const int row = blockIdx.x, lane = threadIdx.x, id = ids[row];
    const int w = widths[id], lo = scales[id];
    // Restrict to a range where scaling is normal and exact. An infinite
    // norm sends every output touching an unsupported operand to repair.
    const bool valid = !w || (lo >= -308 && lo + w - 1 <= 255);
    const int shift = valid ? lo + max(0, w - cap) : 0;
    if (!lane) exps[row] = shift;
    const double factor = __longlong_as_double(static_cast<long long>(1023-shift) << 52);
    double full = 0, tail = 0;
    for (int j = lane; j < k; j += threads) {
        const double x = valid ? __dmul_rn(src[std::size_t(id)*k+j], factor) : 0;
        const double kept = trunc(x);
        head[std::size_t(row)*k+j] = kept;
        const double diff = __dsub_rn(x, kept);
        full = __fma_ru(x, x, full);
        tail = __fma_ru(diff, diff, tail);
    }
    __shared__ double2 buf[threads];
    buf[lane] = make_double2(full,tail);
    __syncthreads();
    for (int d = threads/2; d; d >>= 1) {
        if (lane < d) {
            buf[lane].x = __dadd_ru(buf[lane].x, buf[lane+d].x);
            buf[lane].y = __dadd_ru(buf[lane].y, buf[lane+d].y);
        }
        __syncthreads();
    }
    if (!lane) norms[row] = valid ? make_double2(__dsqrt_ru(buf[0].x), __dsqrt_ru(buf[0].y))
                                 : make_double2(-1., -1.);
}

static __global__ void certify(const int* planes, int pm, int pn, int m, unsigned n,
                               int q, double ratio, const int* sa, const int* sb,
                               const double2* na, const double2* nb, double* out,
                               int stride, const int* rows, const int* cols,
                               unsigned* queue, unsigned* count) {
    const std::size_t slot = std::size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (slot >= std::size_t(m)*n) return;
    const unsigned i = slot % m, j = slot / m;
    const auto x = na[i], y = nb[j];
    if (x.x >= 0 && y.x >= 0) {
        const double bound = __dadd_ru(__dmul_ru(x.y,y.x), __dmul_ru(x.x,y.y));
        const double radius = __dmul_ru(bound, ratio);
        if (radius >= 0 && radius < 0x1p60) {
            ozgpu::DirectInterval z;
            for (int t = 0; t < q; ++t) {
                const int p = ozgpu::tables.prime[t];
                int v = planes[(std::size_t(t)*pn+j)*pm+i] % p;
                if (v < 0) v += p;
                z.add(ozgpu::tables.direct,q,t,p,v);
            }
            unsigned long long bits;
            if (z.certify(ozgpu::tables.product[q], ozgpu::tables.used[q], sa[i]+sb[j],
                          bits, __double2ull_ru(radius))) {
                out[std::size_t(rows[i])*stride+cols[j]] = __longlong_as_double(bits);
                return;
            }
        }
    }
    queue[atomicAdd(count, 1u)] = i*n+j;
}

struct Workspace {
    Buffer<int> zero;
    Buffer<unsigned> queue, count;
    Operand x, y;

    void prepare(const double* src, int k, int pk, Side& side, const Group& g,
                 int cap, int q, Operand& dst) {
        dst.head.reserve(std::size_t(g.count)*k);
        dst.norms.reserve(g.count);
        dst.shift.reserve(g.count);
        side.packed.reserve(std::size_t(g.pad)*pk*q);
        truncate<<<g.count,threads>>>(src,k,side.ids.value+g.id_start,side.width.value,
            side.scale.value,cap,dst.shift.value,dst.head.value,dst.norms.value);
        cuda_check(cudaGetLastError(), "truncate rectangle operand");
        cuda_check(ozgpu::pack(dst.head.value,k,zero.value,nullptr,g.count,g.pad,pk,q,side.packed.value),
                   "pack truncated heads");
    }
};
} // namespace repair
