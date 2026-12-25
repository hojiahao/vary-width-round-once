// replay.py extracts the pinned OpenCL scalar helpers, without the GPU launcher.
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

using uchar = unsigned char;
using ulong = unsigned long;
static_assert(sizeof(long) == 8);
static int clz(ulong x) { return __builtin_clzl(x); }
using std::fma;
using std::frexp;
using std::ldexp;
using std::rint;
#include "opencl_scalar.hpp"
#include "round.cl"

std::uint64_t bits(double x) {
    std::uint64_t result;
    std::memcpy(&result, &x, sizeof(result));
    return result;
}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    std::ifstream file(argv[1], std::ios::binary);
    file.exceptions(std::ios::failbit | std::ios::badbit);
    std::array<std::uint32_t, 4> shape{};
    file.read(reinterpret_cast<char*>(shape.data()), sizeof(shape));
    const auto [m, n, k, count] = shape;
    if (m != 1024 || n != m || k != n || count != 1024) return 3;
    std::vector<double> data((m + n) * k);
    file.read(reinterpret_cast<char*>(data.data()), data.size() * sizeof(double));
    std::size_t original = 0, revised = 0;
    for (unsigned trial = 0; trial < count; ++trial) {
        std::uint64_t index, expected;
        file.read(reinterpret_cast<char*>(&index), sizeof(index));
        file.read(reinterpret_cast<char*>(&expected), sizeof(expected));
        if (index >= m * n) return 4;
        const auto* a = data.data() + index / n * k;
        const auto* b = data.data() + (m + index % n) * k;
        std::array<long, BIN_COUNT> bins{};
        for (unsigned h = 0; h < k; ++h) {
            double residual;
            const double product = TwoProductFMA(a[h], b[h], &residual);
            Accumulate(bins.data(), product);
            if (residual != 0.) Accumulate(bins.data(), residual);
        }
        auto same_sum = bins;
        original += bits(UpstreamRound(same_sum.data())) != expected;
        revised += bits(Round(bins.data())) != expected;
    }
    std::cout << count << ',' << original << ',' << revised << '\n';
}
