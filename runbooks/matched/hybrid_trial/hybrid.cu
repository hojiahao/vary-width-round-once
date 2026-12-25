// One resident product, one stream and one wall clock for every policy.
#include "eft_gram.cu"

namespace {
constexpr unsigned tiled_id = 100;
constexpr unsigned gram_id = 101;
enum Arm { uniform_arm, fixed32_arm, hist32_arm, layout_arm, tiled_arm, shape_arm, hybrid_arm };

constexpr bool eft_shape(int m, int n, int k) {
    const auto padded = [](int x) { return (size_t(x) + 15) / 16 * 16; };
    const size_t area = padded(m) * padded(n);
    return (k <= 96 && area <= 4194304) ||
           (k <= 224 && area <= 393216) ||
           (k <= 256 && area <= 65536);
}
static_assert( eft_shape(2048, 2048, 96) && !eft_shape(2049, 2048, 96));
static_assert( eft_shape(1024, 384, 224) && !eft_shape(1024, 385, 224));
static_assert( eft_shape(256, 256, 256) && !eft_shape(257, 256, 256));
static_assert(!eft_shape(2000, 2000, 240) && !eft_shape(16, 16, 257));

// Test A == B^T bitwise on *every* eligible call. Only this 4-byte flag
// controls the branch. The benchmark's offline identity never reaches it.
bool gram_match(Product* d) {
    cuda_check(cudaMemsetAsync(d->errors.value, 0, 2*sizeof(unsigned)), "reset Gram flags");
    const size_t length = size_t(d->n) * d->k;
    const unsigned blocks = unsigned(std::min<size_t>(65535, (length+255)/256));
    gram_identity<<<blocks,256>>>(d->a.value, d->bt.value, length, d->errors.value+1);
    cuda_check(cudaGetLastError(), "Gram identity");
    unsigned mismatch = 0;
    cuda_check(cudaMemcpy(&mismatch, d->errors.value+1, sizeof(unsigned), cudaMemcpyDeviceToHost),
               "synchronize Gram decision");
    return mismatch == 0;
}

void verified_gram(Product* d, unsigned size) {
    const unsigned n = unsigned(d->n);
    const dim3 grid((n+tile-1)/tile, (n+tile-1)/tile);
    gram_filter<<<grid,dim3(tile,tile)>>>(d->a.value, d->result.value, d->n, d->k, d->errors.value);
    cuda_check(cudaGetLastError(), "Gram EFT");
    const unsigned lower = (size+n)/2;
    ozwide::fallback_kernel<<<(lower+63ULL)/64,64>>>(
        d->a.value, d->bt.value, d->result.value, d->n, d->k, LowerTriangle{n}, lower);
    cuda_check(cudaGetLastError(), "Gram exact replay");
    mirror_gram<<<grid,dim3(tile,tile)>>>(d->result.value, d->n, d->errors.value+1);
    cuda_check(cudaGetLastError(), "Gram mirror");
    cuda_check(cudaDeviceSynchronize(), "finish verified Gram");
}

struct Decision {
    unsigned selected;
    unsigned gram_check; // 0 bypassed, 1 verified, 2 mismatch -> general tiled
};

Decision product(Product* d, unsigned size, int arm) {
    if (arm == tiled_arm || ((arm == shape_arm || arm == hybrid_arm) &&
                             eft_shape(d->m, d->n, d->k))) {
        const bool check = arm == hybrid_arm && d->m == d->n;
        if (check && gram_match(d)) {
            verified_gram(d, size);
            return {gram_id, 1};
        }
        run_tiled(d, size);
        return {tiled_id, check ? 2u : 0u};
    }
    Method method = Method::automatic_layout;
    switch (arm) {
        case uniform_arm: method = Method::global; break;
        case fixed32_arm: method = Method::group32; break;
        case hist32_arm: method = Method::automatic_hist32; break;
        case layout_arm: case shape_arm: case hybrid_arm: break;
        default: throw std::invalid_argument("invalid hybrid policy");
    }
    engine->run(method, d->a.value, d->bt.value, d->result.value);
    cuda_check(cudaDeviceSynchronize(), "finish residue product");
    return {unsigned(engine->selected()), 0};
}
} // namespace

// stats: witness errors, reference errors, actual path, identity result, EFT repairs
EXPORT const char* hybrid_run(Product* d, int arm, double* ms, unsigned* stats) {
    try {
        if (!engine) throw std::logic_error("freeze the uniform reference first");
        if (d->m > 65535 * tile || size_t(d->m)*d->n > std::numeric_limits<int>::max())
            throw std::length_error("hybrid input exceeds supported grid");
        const unsigned size = unsigned(d->m)*d->n;
        const auto warm = product(d, size, arm);
        cuda_check(cudaMemset(d->result.value, 0xff, size_t(size)*sizeof(double)), "poison output");
        cuda_check(cudaDeviceSynchronize(), "prepare measured product");
        const auto start = std::chrono::steady_clock::now();
        const auto decision = product(d, size, arm);
        *ms = std::chrono::duration<double,std::milli>(
            std::chrono::steady_clock::now()-start).count();
        if (warm.selected != decision.selected || warm.gram_check != decision.gram_check)
            throw std::runtime_error("dispatch differs from warmup");
        stats[2] = decision.selected;
        stats[3] = decision.gram_check;
        stats[4] = 0;
        if (decision.selected == tiled_id || decision.selected == gram_id)
            cuda_check(cudaMemcpy(stats+4, d->errors.value, sizeof(unsigned), cudaMemcpyDeviceToHost),
                       "read exact replay count");
        cuda_check(cudaMemset(d->errors.value, 0, 2*sizeof(unsigned)), "reset mismatches");
        compare<<<(size+255ULL)/256,256>>>(d->result.value, d->reference.value, size,
                                          d->witnesses.value, d->count, d->errors.value);
        cuda_check(cudaGetLastError(), "compare hybrid output");
        cuda_check(cudaMemcpy(stats, d->errors.value, 2*sizeof(unsigned), cudaMemcpyDeviceToHost),
                   "read checks");
        return nullptr;
    } catch (const std::exception& e) {
        message = e.what();
        return message.c_str();
    }
}
