// Stream a small block of PPE columns' width statistics without keeping six
// n-by-n matrices resident. The Python driver checks all three operand hashes.
#include <algorithm>
#include <bit>
#include <cfenv>
#include <cstdint>

extern "C" void scan(int rows, int n, const double* data, int* lo, int* hi) {
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < n; ++j) {
            auto bits = std::bit_cast<std::uint64_t>(data[i*n+j]);
            int exponent = (bits >> 52) & 2047;
            auto mantissa = bits & ((1ULL << 52) - 1);
            if (exponent) mantissa |= 1ULL << 52;
            if (!mantissa) continue;
            int shift = std::max(1, exponent) - 1075;
            lo[j] = std::min(lo[j], shift + std::countr_zero(mantissa));
            hi[j] = std::max(hi[j], shift + 63 - std::countl_zero(mantissa));
        }
    }
}

// Only the lower endpoint of AX and the two endpoints of BX are needed.
extern "C" int sparse(int rows, int n, const int* starts, const int* column,
                      const double* data, const double* x, double* dst, int upper) {
    int old = std::fegetround();
    if (std::fesetround(upper ? FE_UPWARD : FE_DOWNWARD)) return -1;
    std::fill(dst, dst + rows*n, 0.);
    for (int i = 0; i < rows; ++i) {
        for (int p = starts[i]; p < starts[i+1]; ++p) {
            const double* row = x + column[p]*n;
            for (int j = 0; j < n; ++j) dst[i*n+j] += data[p]*row[j];
        }
    }
    return std::fesetround(old);
}

extern "C" int residual(int rows, int n, const double* lambda, double* alo,
                        const double* blo, const double* bhi) {
    int old = std::fegetround();
    if (std::fesetround(FE_DOWNWARD)) return -1;
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < n; ++j) {
            int k = i*n+j;
            double q = -lambda[j];
            alo[k] += q * (q >= 0 ? blo[k] : bhi[k]);
        }
    }
    return std::fesetround(old);
}
