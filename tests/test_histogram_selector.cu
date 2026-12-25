// Host planner only. Build with nvcc -std=c++17 -Isrc/cuda
// -DOZAKI_ENABLE_HISTOGRAM_SELECTOR tests/test_histogram_selector.cu -lcublas
#include "gpu_methods.cuh"
#include <iostream>
#include <random>

using namespace ozbench;

static void check_partition(const detail::Partition& actual, const detail::Partition& expected) {
    if (actual.ids != expected.ids || actual.groups.size() != expected.groups.size())
        throw std::logic_error("histogram changed the permutation or number of groups");
    for (std::size_t i = 0; i < actual.groups.size(); ++i) {
        const auto& a = actual.groups[i];
        const auto& e = expected.groups[i];
        if (a.width != e.width || a.count != e.count || a.pad != e.pad || a.id_start != e.id_start)
            throw std::logic_error("histogram changed a group");
    }
}

int main() {
    ozgpu::Tables basis;
    detail::cuda_check(ozgpu::build_tables(basis), "build tables");
    std::mt19937 rng(20261223);
    int uniform = 0, fine = 0, coarse = 0, overrides = 0;
    for (int k : {1, 256, 257, 2048, 137438, 137439}) {
        const int kpad = detail::padded(k, 32);
        for (int trial = 0; trial < 96; ++trial) {
            std::vector<int> left(511 + rng() % 512), right(511 + rng() % 512);
            for (auto* widths : {&left, &right}) {
                for (int& width : *widths) {
                    switch (trial % 6) {
                        case 0: width = 0; break;
                        case 1: width = (rng() % 2) ? 8 : 129; break;
                        case 2: width = (rng() % 16) ? 1 + rng() % 32 : 130; break;
                        case 3: width = rng() % 161; break;
                        case 4: width = (rng() % 2) ? 2098 : 0; break;
                        default: width = rng() % 2099;
                    }
                }
            }
            const int m = static_cast<int>(left.size()), n = static_cast<int>(right.size());
            detail::ConfigCache reference;
            auto rows8 = detail::partition(left, Method::group8);
            auto cols8 = detail::partition(right, Method::group8);
            const bool use8 = detail::prefer_grouped(rows8, cols8, m, n, k, kpad, reference, basis);
            const auto rows32 = detail::partition(left, Method::group32);
            const auto cols32 = detail::partition(right, Method::group32);
            const bool use32 = detail::prefer_grouped(rows32, cols32, m, n, k, kpad, reference, basis);
            for (bool include32 : {false, true}) {
                Method expected = use8 ? Method::group8 : Method::global;
                // For admissible plans all rectangles use residues or zero,
                // so mixed_plan_cost computes the same total work independently.
                if (include32 && use32 &&
                    (!use8 || detail::mixed_plan_cost(rows32, cols32, k, kpad, reference, basis) <
                              detail::mixed_plan_cost(rows8, cols8, k, kpad, reference, basis)))
                    expected = Method::group32;
                detail::ConfigCache cache;
                detail::Partition rows, cols;
                const auto actual = detail::histogram_plan(left, right, k, kpad, cache, basis,
                                                           include32, rows, cols);
                if (actual != expected) throw std::logic_error("different selector decision");
                check_partition(rows, detail::partition(left, expected));
                check_partition(cols, detail::partition(right, expected));
                uniform += actual == Method::global;
                fine += actual == Method::group8;
                coarse += actual == Method::group32;
                if (include32) {
                    const int q = detail::channels(rows8.groups.back().width, cols8.groups.back().width, k, basis);
                    if (expected == Method::global && k <= 256 && q >= 25) {
                        expected = Method::group32;
                        ++overrides;
                    }
                    const auto candidate = detail::histogram_plan(left, right, k, kpad, cache, basis,
                                                                  true, rows, cols, short_dot_q_cutoff);
                    if (candidate != expected) throw std::logic_error("short-dot decision mismatch");
                    check_partition(rows, detail::partition(left, expected));
                    check_partition(cols, detail::partition(right, expected));
                }
            }
        }
    }
    if (!uniform || !fine || !coarse || !overrides) throw std::logic_error("missing selector coverage");
    std::cout << "Host plans passed: global=" << uniform << " group8=" << fine
              << " group32=" << coarse << " short-dot overrides=" << overrides << '\n';
}
