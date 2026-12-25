// Build this translation unit once per packing policy. Only the C entry points
// cross DSO boundaries. In particular each DSO owns its GpuMethods and tables.
#include "gpu_methods.cuh"
#include <chrono>
#include <memory>

#define EXPORT extern "C" __attribute__((visibility("default")))
using ozbench::detail::cuda_check;
using ozbench::detail::Buffer;
using ozbench::Method;
using Word = unsigned long long;

// The common buffer layout is independent of the selected packing algorithm.
struct Product {
    int m, n, k, count;
    Buffer<double> a, bt, result, reference;
    Buffer<Word> witnesses; // pairs of (linear offset, correctly rounded bits)
    Buffer<unsigned> errors;
};

namespace {
std::unique_ptr<ozbench::GpuMethods> engine;
std::string message;

template<class T>
void upload(Buffer<T>& dst, const T* src, size_t count) {
    dst.reserve(count);
    cuda_check(cudaMemcpy(dst.value, src, count*sizeof(T), cudaMemcpyHostToDevice), "upload");
}

__global__ void compare(const double* result, const double* reference, unsigned size,
                        const Word* witnesses, unsigned count, unsigned* errors) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count && Word(__double_as_longlong(result[witnesses[2*i]])) != witnesses[2*i+1])
        atomicAdd(errors, 1u);
    const bool wrong = i < size && (__double_as_longlong(result[i]) !=
                                     __double_as_longlong(reference[i]) || !isfinite(result[i]));
    // Aggregate per warp. Native DGEMM can differ at almost every position.
    const unsigned mask = __ballot_sync(0xffffffffu, wrong);
    if (mask && threadIdx.x % 32 == 0)
        atomicAdd(errors+1, unsigned(__popc(mask)));
}
}

EXPORT const void* matched_pack(int* barrett, int* channels) {
    *barrett = OZAKI_PACK_BARRETT;
    *channels = OZAKI_PACK_CHANNELS;
#ifdef OZAKI_ENABLE_VECTOR_PACK
    return reinterpret_cast<const void*>(ozgpu::pack_vector_kernel);
#else
    return reinterpret_cast<const void*>(ozgpu::pack_kernel);
#endif
}

EXPORT const char* matched_open(Product** data, int m, int n, int k, int count,
                                const double* inputs) {
    try {
        auto d = std::make_unique<Product>();
        d->m=m;
        d->n=n;
        d->k=k;
        d->count=count;
        const size_t left = size_t(m)*k, right = size_t(n)*k;
        upload(d->a, inputs, left);
        upload(d->bt, inputs+left, right);
        upload(d->witnesses, reinterpret_cast<const Word*>(inputs+left+right), 2*count);
        d->result.reserve(size_t(m)*n);
        d->reference.reserve(size_t(m)*n);
        d->errors.reserve(2);
        *data = d.release();
        return nullptr;
    } catch (const std::exception& e) {
        message = e.what();
        return message.c_str();
    }
}

// Policy -1 freezes the original uniform output once, outside all timed calls.
EXPORT const char* matched_run(Product* d, int policy, double* ms, unsigned* stats) {
    try {
        if (!engine) engine = std::make_unique<ozbench::GpuMethods>(d->m,d->n,d->k);
        const auto method = policy < 0 ? Method::global : static_cast<Method>(policy);
        const auto run = [&]() {
            engine->run(method,d->a.value,d->bt.value,d->result.value);
            cuda_check(cudaDeviceSynchronize(), "finish product");
        };
        const unsigned size = unsigned(d->m)*d->n;
        const size_t bytes = sizeof(double)*size;
        run(); // paired warmup, including any workspace growth
        cuda_check(cudaMemset(d->result.value,0xff,bytes), "poison output");
        cuda_check(cudaDeviceSynchronize(), "prepare product");
        const auto start = std::chrono::steady_clock::now();
        run();
        *ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        if (policy < 0)
            cuda_check(cudaMemcpy(d->reference.value,d->result.value,bytes,cudaMemcpyDeviceToDevice),
                       "freeze uniform reference");
        cuda_check(cudaMemset(d->errors.value,0,2*sizeof(unsigned)), "clear counters");
        compare<<<(size+255ULL)/256,256>>>(d->result.value,d->reference.value,size,
                                          d->witnesses.value,d->count,d->errors.value);
        cuda_check(cudaGetLastError(), "compare outputs");
        cuda_check(cudaMemcpy(stats,d->errors.value,2*sizeof(unsigned),cudaMemcpyDeviceToHost),
                   "read error counts");
        stats[2] = unsigned(engine->selected());
        stats[3] = engine->batch_calls();
        stats[4] = engine->low_precision_products();
        stats[5] = engine->fallback_rectangles();
        return nullptr;
    } catch (const std::exception& e) {
        message = e.what();
        return message.c_str();
    }
}

EXPORT void matched_close(Product* owned) {
    engine.reset();
    delete owned;
}
