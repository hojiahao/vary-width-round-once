// nvcc -std=c++17 -O2 -arch=sm_80 -DOZAKI_ENABLE_DIRECT_CRT=1 tests/test_direct_device.cu -o /tmp/test_direct_device
// The oracle below is a set of exact dyadics with analytically known
// binary64 words. Neither the CPU direct-CRT nor Garner supplies those words.
#include "../src/cuda/gpu_residue.cuh"
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <vector>

#if !defined(OZAKI_ENABLE_DIRECT_CRT) || !OZAKI_ENABLE_DIRECT_CRT
#error "Compile with -DOZAKI_ENABLE_DIRECT_CRT=1"
#endif

using Word = unsigned long long;

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(status));
        std::exit(2);
    }
}

// Probe the actual device certificate before running the public recovery
// entry point, which also covers the Garner fallback.
__global__ void probe(const int* planes, int rows, int q, const int* exponents,
                      int* accepted, Word* bits) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    ozgpu::DirectInterval interval{};
    for (int t = 0; t < q; ++t) {
        const int p = ozgpu::tables.prime[t];
        int r = planes[t * rows + i] % p;
        if (r < 0) r += p;
        interval.add(ozgpu::tables.direct, q, t, p, r);
    }
    accepted[i] = interval.certify(ozgpu::tables.product[q], ozgpu::tables.used[q],
                                   exponents[i], bits[i]);
}

struct Case {
    Word magnitude;
    int exponent;
    Word expected;
};

int main() {
    constexpr Word one = 0x3ff0000000000000ULL, inf = 0x7ff0000000000000ULL;
    constexpr Word sign = 1ULL << 63, two53 = 1ULL << 53;
    // Exact value = magnitude * 2^exponent. Halfway values select the even
    // significand, including the subnormal/normal and finite/infinite edges.
    const Case cases[] = {
        {0, 0, 0}, {1, 0, one}, {1, -1076, 0}, {1, -1075, 0}, {1, -1074, 1},
        {3, -1075, 2}, {5, -1075, 2}, {1, 1023, 0x7fe0000000000000ULL},
        {1, 1024, inf}, {two53 - 1, -1075, 1ULL << 52},
        {two53 + 1, -53, one}, {two53 + 3, -53, one + 2},
        {2 * two53 - 1, -53, 0x4000000000000000ULL},
        {two53 - 1, 971, inf - 1}, {2 * two53 - 1, 970, inf},
        {4 * two53 - 3, 969, inf - 1},
        {2 * two53 + 1, -54, one}, {2 * two53 + 3, -54, one + 1}
    };
    ozgpu::Tables host;
    check(ozgpu::build_tables(host));
    check(ozgpu::setup());
    constexpr int capacity = 128;
    int *planes, *scales, *zero, *accepted;
    Word* bits;
    double* output;
    check(cudaMalloc(&planes, capacity * ozgpu::max_q * sizeof(int)));
    check(cudaMalloc(&scales, capacity * sizeof(int)));
    check(cudaMalloc(&zero, sizeof(int)));
    check(cudaMemset(zero, 0, sizeof(int)));
    check(cudaMalloc(&accepted, capacity * sizeof(int)));
    check(cudaMalloc(&bits, capacity * sizeof(Word)));
    check(cudaMalloc(&output, capacity * sizeof(double)));

    int direct = 0, fallback = 0, mismatches = 0, full_direct = 0, full_fallback = 0;
    for (int q = 1; q <= ozgpu::max_q; ++q) {
        const int used = host.used[q];
        const int product_bits = 32 * used - __builtin_clz(host.product[q][used - 1]);
        std::vector<int> exponents;
        std::vector<Word> expected;
        std::vector<std::vector<int>> by_channel(q);
        for (const auto& item : cases) {
            const int size = item.magnitude ? 64 - __builtin_clzll(item.magnitude) : 1;
            const int large_shift = product_bits - size - 2;
            if (large_shift < 0) continue;
            // Both placements have the same real value. The larger one
            // exercises high CRT limbs. Both satisfy 2*|S| < P strictly.
            for (int shift : {0, large_shift}) {
                for (bool negative : {false, true}) {
                    exponents.push_back(item.exponent - shift);
                    expected.push_back(item.expected | (negative && item.magnitude ? sign : 0));
                    for (int t = 0; t < q; ++t) {
                        const int p = host.prime[t];
                        int r = item.magnitude % p;
                        for (int j = 0; j < shift; ++j) r = 2 * r % p;
                        if (negative && r) r = p - r;
                        // Use signed INT32 representatives near both limits.
                        const int low = INT_MIN + (r - INT_MIN % p + p) % p;
                        const int high = INT_MAX - (INT_MAX % p - r + p) % p;
                        by_channel[t].push_back((negative ^ (t & 1)) ? low : high);
                    }
                }
            }
        }
        const int rows = static_cast<int>(expected.size());
        if (rows > capacity || rows == 0) return 3;
        std::vector<int> flat;
        for (const auto& channel : by_channel) flat.insert(flat.end(), channel.begin(), channel.end());
        check(cudaMemcpy(planes, flat.data(), flat.size() * sizeof(int), cudaMemcpyHostToDevice));
        check(cudaMemcpy(scales, exponents.data(), rows * sizeof(int), cudaMemcpyHostToDevice));
        probe<<<1, capacity>>>(planes, rows, q, scales, accepted, bits);
        check(cudaGetLastError());
        check(ozgpu::recover(planes, rows, 1, rows, 1, q, nullptr, nullptr, scales, zero, output, 1));
        std::vector<int> hits(rows);
        std::vector<Word> cert(rows), result(rows);
        check(cudaMemcpy(hits.data(), accepted, rows * sizeof(int), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(cert.data(), bits, rows * sizeof(Word), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(result.data(), output, rows * sizeof(Word), cudaMemcpyDeviceToHost));
        for (int i = 0; i < rows; ++i) {
            if (hits[i]) ++direct;
            else ++fallback;
            if (q == ozgpu::max_q) {
                if (hits[i] && expected[i] == one) ++full_direct;
                if (!hits[i] && expected[i] == one) ++full_fallback;
            }
            if (result[i] != expected[i] || (hits[i] && cert[i] != expected[i])) {
                if (++mismatches <= 8)
                    std::fprintf(stderr, "q=%d row=%d direct=%d got=%016llx expected=%016llx\n",
                                 q, i, hits[i], result[i], expected[i]);
            }
        }
    }
    check(cudaFree(planes));
    check(cudaFree(scales));
    check(cudaFree(zero));
    check(cudaFree(accepted));
    check(cudaFree(bits));
    check(cudaFree(output));
    std::printf("prefixes=%d outputs=%d direct=%d fallback=%d q54_one_direct=%d "
                "q54_one_fallback=%d mismatches=%d\n", ozgpu::max_q, direct + fallback,
                direct, fallback, full_direct, full_fallback, mismatches);
    return mismatches || !direct || !fallback || !full_direct || !full_fallback;
}
