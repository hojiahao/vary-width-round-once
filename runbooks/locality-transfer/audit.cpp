// Independent CPU reference. Bin products by binary exponent, then use
// the repository's signed arbitrary-precision summation and RN-even conversion.
#include "exact.hpp"
#include <algorithm>
#include <vector>

namespace {
struct Terms {
    std::vector<exact::Dyadic> entries;
    int low = 0;
    int high = 0;
    Terms(const double* src, std::size_t size) : entries(size) {
        std::transform(src, src + size, entries.begin(), exact::decompose);
        bool first = true;
        for (const auto& item : entries) {
            if (!item.significand) continue;
            low = first ? item.exponent : std::min(low, item.exponent);
            high = first ? item.exponent : std::max(high, item.exponent);
            first = false;
        }
    }
};
}

// The largest sum of magnitudes in one bin is < 2^106 * 2^16.
// Return -1 for unsupported inputs. A dot product of exact value zero
// is returned as positive zero, independently of the signs of its terms.
extern "C" int reference(int m, int n, int k, const double* a, const double* bt, double* dest) {
    if (m < 1 || n < 1 || k < 1 || k > 65536) return -1;
    try {
        Terms left(a, std::size_t(m) * k);
        Terms right(bt, std::size_t(n) * k);
        const int base = left.low + right.low;
        const int count = left.high + right.high - base + 1;
        #pragma omp parallel
        {
            std::vector<__int128> bins(count);
            #pragma omp for schedule(dynamic, 4)
            for (int i = 0; i < m; ++i) {
                const auto* row = left.entries.data() + std::size_t(i) * k;
                for (int j = 0; j < n; ++j) {
                    const auto* col = right.entries.data() + std::size_t(j) * k;
                    std::fill(bins.begin(), bins.end(), 0);
                    for (int r = 0; r < k; ++r) {
                        const auto x = row[r], y = col[r];
                        if (x.significand && y.significand) {
                            bins[x.exponent + y.exponent - base] +=
                                static_cast<__int128>(x.significand) * y.significand;
                        }
                    }
                    exact::cpp_int sum = 0;
                    for (int e = 0; e < count; ++e) {
                        if (bins[e]) sum += exact::cpp_int(bins[e]) << e;
                    }
                    dest[std::size_t(i) * n + j] = exact::round_binary(sum, base);
                }
            }
        }
        return 0;
    } catch (const std::exception&) {
        return -1;
    }
}
