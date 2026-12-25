#include "gpu_methods.cuh"
#include <iostream>
#include <random>

using namespace ozbench;

// Test the actual host planner without initializing a CUDA context.
static void check_buckets() {
    ozgpu::Tables basis;
    detail::cuda_check(ozgpu::build_tables(basis), "build tables");
    std::mt19937 rng(20261222);
    const std::vector<int> edge{0, 1, 16, 30, 63, 259, 260, 307, 321, 322, 323, 353, 674};
    int merged = 0;
    for (int k : {1, 3594, 137438, 137439}) {
        for (auto method : {Method::group4, Method::group8, Method::group16, Method::group32}) {
            for (int trial = 0; trial < 32; ++trial) {
                std::vector<int> left = edge, right{0, 1};
                if (trial == 1) right = {0, 0};
                if (trial > 1) {
                    for (int i = 0; i < 24; ++i) {
                        left.push_back(rng() % 1024);
                        right.push_back(rng() % 1024);
                    }
                }
                std::shuffle(left.begin(), left.end(), rng);
                auto rows = detail::partition(left, method);
                auto cols = detail::partition(right, method);
                detail::ConfigCache cache;
                auto paths = [&] {
                    std::vector<int> result(left.size() * right.size(), -2);
                    for (const auto& r : rows.groups) {
                        for (const auto& c : cols.groups) {
                            const int q = detail::get_channels(r.width, c.width, k, cache, basis);
                            for (int i = 0; i < r.count; ++i)
                                for (int j = 0; j < c.count; ++j) {
                                    const int ri = rows.ids.at(r.id_start + i);
                                    const int ci = cols.ids.at(c.id_start + j);
                                    int& element = result.at(ri * right.size() + ci);
                                    if (element != -2) throw std::logic_error("duplicate output");
                                    element = q;
                                }
                        }
                    }
                    if (std::find(result.begin(), result.end(), -2) != result.end())
                        throw std::logic_error("missing output");
                    return result;
                };
                const auto before = paths();
                const auto groups = rows.groups.size() + cols.groups.size();
                detail::merge_wide_suffix(rows, cols, k, cache, basis);
                detail::merge_wide_suffix(cols, rows, k, cache, basis);
                merged += rows.groups.size() + cols.groups.size() < groups;
                if (paths() != before) throw std::logic_error("changed output path");
            }
        }
    }
    if (!merged || detail::channels(322, 1, 3594, basis) != 54)
        throw std::logic_error("bad strict width threshold");
    std::cout << "512 host plans passed, " << merged << " with merged bins\n";
}

// A non-aligned base, permuted odd-pitch rows, a partial vector, and padding
// must all agree byte for byte with the scalar kernel.
static void check_packing() {
    using detail::cuda_check;
    cuda_check(ozgpu::setup(), "setup");
    constexpr int nr = 5, pr = 16, q = ozgpu::max_q;
    const int permutation[nr] = {3, 0, 4, 2, 1};
    detail::Buffer<int> ids, scales, widths;
    ids.reserve(nr);
    scales.reserve(nr);
    widths.reserve(nr);
    cuda_check(cudaMemcpy(ids.value, permutation, sizeof(permutation), cudaMemcpyHostToDevice), "ids");
    for (int k : {1, 3, 4, 5, 31, 32, 33, 63, 997}) {
        const int pad = detail::padded(k, 32);
        const int bytes = pr * pad * q;
        std::vector<double> input(nr * k + 1);
        const double cases[]{0.0, -0.0, 1.5, -2.25, 0x1p-1074, -0x1.fffffffffffffp1023};
        for (std::size_t i = 0; i < input.size(); ++i) input[i] = cases[i % 6];
        detail::Buffer<double> x;
        detail::Buffer<signed char> ref, candidate;
        x.reserve(input.size());
        ref.reserve(bytes);
        candidate.reserve(bytes + 1);
        cuda_check(cudaMemcpy(x.value, input.data(), input.size()*sizeof(double),
                              cudaMemcpyHostToDevice), "input");
        for (int offset : {0, 1}) {
            const double* src = x.value + offset;
            cuda_check(ozgpu::scan(src, nr, k, widths.value, scales.value), "scan");
            const dim3 grid((pr * pad + 255) / 256, (q + OZAKI_PACK_CHANNELS - 1) / OZAKI_PACK_CHANNELS);
            ozgpu::pack_kernel<<<grid,256>>>(src,k,scales.value,ids.value,nr,pr,pad,q,ref.value);
            cuda_check(cudaGetLastError(), "reference launch");
            std::vector<signed char> expected(bytes), actual(bytes);
            cuda_check(cudaMemcpy(expected.data(), ref.value, bytes, cudaMemcpyDeviceToHost), "reference");
            for (int out_offset : {0, 1}) {
                auto* out = candidate.value + out_offset;
                cuda_check(cudaMemset(out, 0x80, bytes), "poison bytes");
                cuda_check(ozgpu::pack(src,k,scales.value,ids.value,nr,pr,pad,q,out), "pack");
                cuda_check(cudaMemcpy(actual.data(), out, bytes, cudaMemcpyDeviceToHost), "candidate");
                if (actual != expected) throw std::logic_error("different residue planes");
            }
        }
    }
    std::cout << "36 device packing comparisons passed\n";
}

int main(int argc, char** argv) {
    check_buckets();
    if (argc == 1) check_packing();
    else if (argc != 2 || std::string(argv[1]) != "--host-only")
        throw std::invalid_argument("expected no argument or --host-only");
}
