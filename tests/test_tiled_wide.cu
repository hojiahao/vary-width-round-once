// Build twice, with and without OZAKI_ENABLE_INTERVAL_FILTER.
#define OZAKI_TILED_WIDE 1
#define OZAKI_ENABLE_MERGED_WIDE
#include "gpu_wide.cuh"

#include <algorithm>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <string>

using namespace ozwide;

template<class Layout>
void check_layout(Layout schedule, const std::vector<unsigned>& expected, int stride,
                  std::size_t outputs) {
    std::vector<unsigned> actual(expected.size());
    for (std::size_t t = 0; t < schedule.tiles(outputs); ++t) {
        const auto tile = schedule.tile(t, outputs);
        for (unsigned r = 0; r < tile_side; ++r) {
            for (unsigned c = 0; c < tile_side; ++c) {
                const int i = tile.row(r), j = tile.col(c);
                if (i >= 0 && j >= 0) ++actual.at(std::size_t(i) * stride + j);
            }
        }
    }
    if (actual != expected) throw std::logic_error("tile coverage");
}

void layouts() {
    std::mt19937 rng(20261225);
    for (int m = 1; m <= 33; ++m) {
        for (int n = 1; n <= 33; ++n) {
            std::vector<int> rows(m), cols(n);
            std::iota(rows.begin(), rows.end(), 0);
            std::iota(cols.begin(), cols.end(), 0);
            std::shuffle(rows.begin(), rows.end(), rng);
            std::shuffle(cols.begin(), cols.end(), rng);
            std::vector<unsigned> expected(m * n, 1);
            check_layout(Rectangle{nullptr, nullptr, n}, expected, n, m * n);
            std::fill(expected.begin(), expected.end(), 0);
            std::vector<WideRange> ranges;
            std::size_t count = 0;
            for (int first = 0; first < m;) {
                const int height = std::min(m - first, int(rng() % 19) + 1);
                const int offset = rng() % n, width = n - offset;
                count += height * width;
                ranges.push_back({count, first, offset, width});
                for (int r = first; r < first + height; ++r)
                    for (int c = offset; c < n; ++c) ++expected[rows[r] * n + cols[c]];
                first += height;
            }
            index_tiles(ranges);
            const WideBatch batch{rows.data(), cols.data(), ranges.data(), int(ranges.size()),
                                  ranges.back().tile_end};
            check_layout(batch, expected, n, count);
        }
    }
    std::cout << "rectangle_layouts=1089 merged_layouts=1089\n";
}

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<class T>
T* copy(const std::vector<T>& input) {
    T* out;
    check(cudaMalloc(&out, input.size() * sizeof(T)));
    check(cudaMemcpy(out, input.data(), input.size() * sizeof(T), cudaMemcpyHostToDevice));
    return out;
}

void device(int k) {
    constexpr int m = 19, n = 13;
    std::vector<int> rows(m), cols(n);
    std::vector<double> a(m*k), bt(n*k);
    const double tiny = 0x1p-1074, large = 0x1.fffffffffffffp1023;
    for (int i = 0; i < m; ++i) {
        rows[i] = (i * 7) % m;
        const double sign = (i & 1) ? -1. : 1.;
        if (i % 3 == 0) {
            a[i*k] = large;
            a[i*k+1] = -large;
            a[i*k+2] = sign;
            a[i*k+3] = sign * 0x1p-53;
        } else if (i % 3 == 1) {
            a[i*k+2] = sign;
        }
        if (i % 3 != 1) a[i*k+k-1] = sign * tiny;
    }
    for (int j = 0; j < n; ++j) {
        cols[j] = (j * 5) % n;
        bt[j*k] = bt[j*k+1] = large;
        bt[j*k+2] = bt[j*k+3] = 1.;
        bt[j*k+k-1] = tiny;
    }
    std::vector<WideRange> ranges{{9 * n, 0, 0, n}, {9 * n + 10 * 7, 9, 6, 7}};
    index_tiles(ranges);
    auto x = copy(a), y = copy(bt);
    auto ri = copy(rows), ci = copy(cols);
    auto metadata = copy(ranges);
    for (bool merged : {false, true}) {
        std::vector<double> actual(m*n, 42.), expected = actual;
        double* out = copy(actual);
        if (merged) {
            const WideBatch batch{ri, ci, metadata, 2, ranges.back().tile_end};
            dispatch(x, y, out, n, k, batch, ranges.back().end);
        } else {
            rectangle(x, y, out, m, n, k, ri, ci, m, n);
        }
        for (int r = 0; r < m; ++r) {
            const int i = rows[r];
            // Exact cancellation leaves a tie plus 2^-2148, a unit or
            // a signed underflow. Unscheduled positions retain the sentinel.
            const double magnitude = i % 3 == 0 ? 0x1.0000000000001p0 : i % 3 == 1 ? 1. : 0.;
            for (int c = merged && r >= 9 ? 6 : 0; c < n; ++c)
                expected[i*n+cols[c]] = i & 1 ? -magnitude : magnitude;
        }
        check(cudaMemcpy(actual.data(), out, m*n*sizeof(double), cudaMemcpyDeviceToHost));
        check(cudaFree(out));
        if (std::memcmp(actual.data(), expected.data(), m*n*sizeof(double)) != 0)
            throw std::logic_error("incorrect tiled wide output or unintended write");
    }
    check(cudaFree(metadata));
    check(cudaFree(ri));
    check(cudaFree(ci));
    check(cudaFree(x));
    check(cudaFree(y));
}

int main(int argc, char** argv) {
    layouts();
    if (argc == 2 && std::string(argv[1]) == "--host-only") return 0;
    if (argc != 1) return 2;
    for (int k : {5, 31, 32, 33, 65, 257}) device(k);
    std::cout << "device_layouts=12 outputs_checked=2964\n";
}
