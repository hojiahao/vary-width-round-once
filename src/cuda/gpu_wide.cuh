#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
#include <limits>

namespace ozwide {
// Products are integer multiples of 2^-2148. Even INT_MAX products of
// maximum finite doubles fit in 4196+31=4227 magnitude bits.
constexpr int limbs = 133;
__device__ inline void addword(unsigned* acc,int word,unsigned value) {
    while (value && word < limbs) {
        unsigned old=acc[word]; acc[word] += value;
        value=acc[word++] < old;
    }
}
__device__ inline void decode(unsigned long long u,unsigned long long& mant,int& exponent) {
    unsigned e=(u>>52)&2047;
    mant=u&0xfffffffffffffULL;
    if(e) mant|=1ULL<<52;
    exponent=e?int(e)-1075:-1074;
}
__device__ inline bool bit(const unsigned* x,int i) { return (x[i/32]>>(i%32))&1; }
__device__ inline double round_sum(unsigned* pos,const unsigned* neg) {
    int cmp=0;
    for(int i=limbs-1;i>=0;--i) if(pos[i]!=neg[i]) { cmp=pos[i]>neg[i]?1:-1; break; }
    if(!cmp) return 0.;
    unsigned long long sign=cmp<0?1ULL<<63:0;
    unsigned borrow=0;
    for(int i=0;i<limbs;++i) {
        unsigned a=cmp>0?pos[i]:neg[i], b=cmp>0?neg[i]:pos[i];
        unsigned next=(a<b) || (borrow && a==b);
        pos[i]=a-b-borrow; borrow=next;
    }
    int word=limbs-1;
    while(!pos[word]) --word;
    int top=32*word+31-__clz(pos[word]);
    int high=top-2148;
    if(high>1023) return __longlong_as_double(sign | 0x7ff0000000000000ULL);
    int dropped=high < -1022 ? 1074 : top-52;
    unsigned long long v=0;
    for(int i=top;i>=dropped;--i) v=(v<<1)|bit(pos,i);
    if(bit(pos,dropped-1)) {
        bool sticky=false;
        for(int i=0;i<(dropped-1)/32 && !sticky;++i) sticky=pos[i]!=0;
        unsigned mask=(1u<<((dropped-1)%32))-1;
        sticky |= (pos[(dropped-1)/32]&mask)!=0;
        if(sticky || (v&1)) ++v;
    }
    if(high < -1022) return __longlong_as_double(sign|v);
    if(v==(1ULL<<53)) { ++high; v>>=1; }
    return __longlong_as_double(sign | (static_cast<unsigned long long>(high+1023)<<52) | (v&0xfffffffffffffULL));
}
// Both kernels map a logical dot to the same unpermuted output. Only the
// scheduler changes between a single rectangle and a batch of wide ranges.
struct Rectangle {
    const int* ri;
    const int* ci;
    int cols;

    __device__ int2 indices(std::size_t id) const {
        const int row = int(id / cols), col = int(id % cols);
        return make_int2(ri ? ri[row] : row, ci ? ci[col] : col);
    }
};

#ifdef OZAKI_ENABLE_MERGED_WIDE
struct WideRange {
    std::size_t end;  // Exclusive prefix count of actual dots, without GEMM padding.
    int row_start, col_start, cols;
};

struct WideBatch {
    const int* ri;
    const int* ci;
    const WideRange* ranges;
    int count;

    __device__ int2 indices(std::size_t id) const {
        int lo = 0, hi = count - 1;
        while (lo < hi) {
            const int mid = lo + (hi - lo) / 2;
            if (id < ranges[mid].end) hi = mid;
            else lo = mid + 1;
        }
        const WideRange range = ranges[lo];
        const std::size_t local = id - (lo ? ranges[lo - 1].end : 0);
        return make_int2(ri[range.row_start + int(local / range.cols)],
                         ci[range.col_start + int(local % range.cols)]);
    }
};

// Larger products can still run with the original per-rectangle grids.
#ifdef OZAKI_ENABLE_INTERVAL_FILTER
constexpr std::size_t max_batch_dots = 4ULL * std::numeric_limits<int>::max();
#else
constexpr std::size_t max_batch_dots = 64ULL * std::numeric_limits<int>::max();
#endif
#endif

#ifdef OZAKI_ENABLE_INTERVAL_FILTER
// The exact partial sum is in head + [lo, hi]. TwoSum is error-free
// for finite binary64 sums with gradual underflow. An overflow leaves
// a nonfinite endpoint and forces exact replay.
struct IntervalSum {
    double head = 0, lo = 0, hi = 0;

    __device__ void combine(double x, double lower, double upper) {
        const double sum = __dadd_rn(head, x);
        const double z = __dsub_rn(sum, head);
        const double error = __dadd_rn(__dsub_rn(head, __dsub_rn(sum, z)), __dsub_rn(x, z));
        lo = __dadd_rd(lo, __dadd_rd(error, lower));
        hi = __dadd_ru(hi, __dadd_ru(error, upper));
        head = sum;
    }
};

// One warp reads consecutive terms of a full dot. Both directed FMAs
// enclose the product residual even when it underflows in binary64.
template<class Schedule>
__global__ void interval_filter(const double* a, const double* bt, double* c,
                                int n, int k, Schedule schedule, std::size_t outputs) {
    const unsigned lane = threadIdx.x % 32;
    const size_t id = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    if (id >= outputs) return;
    const int2 index = schedule.indices(id);
    const int i = index.x, j = index.y;
    IntervalSum acc;
    for (unsigned h = lane; h < unsigned(k); h += 32) {
        const double x = a[size_t(i) * k + h];
        const double y = bt[size_t(j) * k + h];
        const double p = __dmul_rn(x, y);
        acc.combine(p, __fma_rd(x, y, -p), __fma_ru(x, y, -p));
    }
    for (int step = 16; step > 0; step >>= 1) {
        const double other = __shfl_down_sync(0xffffffff, acc.head, step);
        const double lower = __shfl_down_sync(0xffffffff, acc.lo, step);
        const double upper = __shfl_down_sync(0xffffffff, acc.hi, step);
        if (lane < step) acc.combine(other, lower, upper);
    }
    if (!lane) {
        const double low = __dadd_rn(acc.head, acc.lo);
        const double high = __dadd_rn(acc.head, acc.hi);
        // Zero marks unresolved outputs, including signed-zero cases.
        c[size_t(i) * n + j] = isfinite(low) && low == high ? low : 0.;
    }
}
#endif

template<class Schedule>
__global__ void fallback_kernel(const double* a,const double* bt,double* c,int n,int k,
                                Schedule schedule,std::size_t outputs) {
    const std::size_t t = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t >= outputs) return;
    const int2 index = schedule.indices(t);
    const int i = index.x, j = index.y;
#ifdef OZAKI_ENABLE_INTERVAL_FILTER
    if (c[size_t(i) * n + j] != 0.) return;
#endif
    unsigned pos[limbs]={}, neg[limbs]={};
    for(int h=0;h<k;++h) {
        unsigned long long x=__double_as_longlong(a[(size_t)i*k+h]), y=__double_as_longlong(bt[(size_t)j*k+h]);
        unsigned long long mx,my; int ex,ey;
        decode(x,mx,ex); decode(y,my,ey);
        if(!mx || !my) continue;
        unsigned* acc=((x^y)>>63)?neg:pos;
        unsigned long long lo=mx*my, hi=__umul64hi(mx,my);
        const unsigned terms[4]={(unsigned)lo,(unsigned)(lo>>32),(unsigned)hi,(unsigned)(hi>>32)};
        int offset=ex+ey+2148, shift=offset%32, base=offset/32;
        for(int u=0;u<4;++u) {
            addword(acc,base+u,terms[u]<<shift);
            if(shift) addword(acc,base+u+1,terms[u]>>(32-shift));
        }
    }
    c[(size_t)i*n+j]=round_sum(pos,neg);
}
template<class Schedule>
inline void dispatch(const double* a,const double* bt,double* c,int n,int k,
                     Schedule schedule,std::size_t outputs,cudaStream_t s=0) {
    const std::size_t blocks = (outputs + 63) / 64;
    if (blocks > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::length_error("wide accumulator rectangle exceeds CUDA grid capacity");
#ifdef OZAKI_ENABLE_INTERVAL_FILTER
    const std::size_t filter_blocks = (outputs + 3) / 4;
    if (filter_blocks > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::length_error("interval filter exceeds CUDA grid capacity");
    interval_filter<<<static_cast<unsigned>(filter_blocks),128,0,s>>>(a,bt,c,n,k,schedule,outputs);
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
#endif
    fallback_kernel<<<static_cast<unsigned>(blocks),64,0,s>>>(a,bt,c,n,k,schedule,outputs);
    cudaError_t e=cudaGetLastError();
    if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
inline void rectangle(const double* a,const double* bt,double* c,int /*m*/,int n,int k,
                      const int* ri,const int* ci,int rows,int cols,cudaStream_t s=0) {
    if (rows <= 0 || cols <= 0)
        throw std::invalid_argument("wide accumulator requires positive rectangle dimensions");
    dispatch(a,bt,c,n,k,Rectangle{ri,ci,cols},static_cast<std::size_t>(rows)*cols,s);
}
}
