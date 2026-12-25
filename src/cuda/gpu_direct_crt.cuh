#pragma once

#ifndef OZAKI_ENABLE_DIRECT_CRT
#define OZAKI_ENABLE_DIRECT_CRT 0
#endif

#if OZAKI_ENABLE_DIRECT_CRT
#if defined(__CUDACC__)
#define OZAKI_CRT_INLINE __host__ __device__ __forceinline__
#else
#define OZAKI_CRT_INLINE inline
#endif

namespace ozgpu {
using DirectFixed = unsigned __int128;
constexpr int direct_fraction_bits = 122;
constexpr DirectFixed direct_unit = DirectFixed{1} << direct_fraction_bits;
constexpr int direct_channels = 54;
static_assert(sizeof(unsigned) == 4 && sizeof(unsigned long long) == 8, "expected 32/64-bit words");

struct DirectTables {
    DirectFixed reciprocal[direct_channels];
    unsigned quotient_multiplier[direct_channels];
    unsigned char remainder[direct_channels];
    unsigned char inverse[direct_channels + 1][direct_channels];
};

inline bool build_direct_tables(DirectTables& out, const int* primes, int count) {
    if (count != direct_channels) return false;
    for (int t = 0; t < count; ++t) {
        const int p = primes[t];
        if (p < 2 || p > 251 || (t && primes[t - 1] <= p)) return false;
        for (int d = 2; d * d <= p; ++d)
            if (p % d == 0) return false;
    }
    for (int t = 0; t < count; ++t) {
        const unsigned p = primes[t];
        out.reciprocal[t] = direct_unit / p;
        out.remainder[t] = static_cast<unsigned char>(direct_unit % p);
        out.quotient_multiplier[t] = ((1U << 24) + p - 1) / p;
        unsigned inv[251]{};
        inv[1] = 1;
        for (unsigned x = 2; x < p; ++x) inv[x] = p - (p / x) * inv[p % x] % p;
        unsigned cofactor = 1;
        for (int q = 1; q <= count; ++q) {
            if (q - 1 != t) cofactor = cofactor * primes[q - 1] % p;
            if (q > t) out.inverse[q][t] = static_cast<unsigned char>(inv[cofactor]);
        }
    }
    return true;
}

namespace direct_detail {
// Stream the exact product from low to high limbs. Keep four words and
// the OR of discarded bits, enough for a single nearest-even rounding.
struct LeadingWords {
    DirectFixed head = 0;
    unsigned sticky = 0;

    OZAKI_CRT_INLINE void push(unsigned word) {
        sticky |= static_cast<unsigned>(head);
        head = (head >> 32) | (static_cast<DirectFixed>(word) << 96);
    }

    OZAKI_CRT_INLINE unsigned long long rounded(int scale, bool negative) const {
        const auto top = static_cast<unsigned long long>(head >> 64);
#if defined(__CUDA_ARCH__)
        const int index = 127 - __clzll(top);
#else
        const int index = 127 - __builtin_clzll(top);
#endif
        const int highest = index + scale;
        const unsigned long long sign = static_cast<unsigned long long>(negative) << 63;
        if (highest > 1023) return sign | 0x7ff0000000000000ULL;
        if (highest < -1075) return sign;
        const int quantum = highest < -1022 ? -1074 : highest - 52;
        const int cut = quantum - scale; // 12..128, including the half-minimum case.
        const DirectFixed halfway = DirectFixed{1} << (cut - 1);
        unsigned long long digits = cut == 128 ? 0 : static_cast<unsigned long long>(head >> cut);
        if ((head & halfway) && (sticky || (head & (halfway - 1)) || (digits & 1ULL))) ++digits;
        if (highest < -1022) return sign | digits;
        // The leading significand bit adds one to the biased exponent.
        // A rounding carry propagates to the next binade, including infinity.
        const auto base = static_cast<unsigned long long>(highest + 1022) << 52;
        return sign | (base + digits);
    }
};

// magnitude and product are nonzero, and used counts significant base-2^32 limbs.
OZAKI_CRT_INLINE unsigned long long endpoint(DirectFixed magnitude, const unsigned* product,
                                             int used, int exponent, bool negative) {
    const unsigned a0 = static_cast<unsigned>(magnitude);
    const unsigned a1 = static_cast<unsigned>(magnitude >> 32);
    const unsigned a2 = static_cast<unsigned>(magnitude >> 64);
    const unsigned a3 = static_cast<unsigned>(magnitude >> 96);
    const int words = a3 ? 4 : a2 ? 3 : a1 ? 2 : 1;
    const int length = words + used;
    LeadingWords result{};
    unsigned long long carry = 0;
    for (int i = 0; i < length - 1; ++i) {
        // Up to four 32x32 products and a carry require at most 66 bits.
        DirectFixed sum = carry;
        if (i < used) sum += static_cast<unsigned long long>(a0) * product[i];
        if (i >= 1 && i - 1 < used) sum += static_cast<unsigned long long>(a1) * product[i - 1];
        if (i >= 2 && i - 2 < used) sum += static_cast<unsigned long long>(a2) * product[i - 2];
        if (i >= 3 && i - 3 < used) sum += static_cast<unsigned long long>(a3) * product[i - 3];
        result.push(static_cast<unsigned>(sum));
        carry = static_cast<unsigned long long>(sum >> 32);
    }
    result.push(static_cast<unsigned>(carry));
    // At most the final word can be zero above the leading bit. The first
    // nonzero bit is therefore at index >= 64, even for a one-word product.
    return result.rounded(exponent - direct_fraction_bits + 32 * (length - 4), negative);
}
} // namespace direct_detail

struct DirectInterval {
    DirectFixed lower = 0;
    unsigned width = 0;

    // r must be normalized to [0,p). Both short divisions have x <= (p-1)^2.
    // floor(x * ceil(2^24/p) / 2^24) is exact since x*p < 2^24.
    OZAKI_CRT_INLINE void add(const DirectTables& tables, int q, int t, unsigned p, unsigned r) {
        const unsigned multiplier = tables.quotient_multiplier[t];
        const unsigned x = r * tables.inverse[q][t];
        const unsigned u = x - (x * multiplier >> 24) * p;
        const unsigned tail = u * tables.remainder[t];
        lower += u * tables.reciprocal[t] + (tail * multiplier >> 24);
        width += (tail != 0); // For odd primes, u != 0 implies a non-integral term.
    }

    OZAKI_CRT_INLINE bool certify(const unsigned* product, int used, int exponent,
                                 unsigned long long& bits, unsigned long long radius = 0) const {
        if (used < 1 || used > 11 || !product[used - 1] || exponent < -2148 || exponent > 2046)
            return false;
        // Truncated products widen the fixed-point enclosure on both sides.
        // Even 54 terms plus a 64-bit radius and half a unit fit in 128 bits.
        if (lower < radius) return false;
        const DirectFixed left = lower - radius;
        const DirectFixed upper = lower + width + radius;
        constexpr DirectFixed half = direct_unit / 2;
        const DirectFixed k = (left + half) >> direct_fraction_bits;
        if (left % direct_unit == half || upper % direct_unit == half ||
            (upper + half) >> direct_fraction_bits != k) return false;
        const DirectFixed center = k << direct_fraction_bits;
        if (left == center && upper == center) {
            bits = 0;
            return true;
        }
        if (left <= center && center <= upper) return false;
        const bool negative = upper < center;
        const auto lo = direct_detail::endpoint(negative ? center - left : left - center,
                                                product, used, exponent, negative);
        const auto hi = direct_detail::endpoint(negative ? center - upper : upper - center,
                                                product, used, exponent, negative);
        if (lo != hi) return false;
        bits = lo;
        return true;
    }
};
} // namespace ozgpu

#undef OZAKI_CRT_INLINE
#endif
