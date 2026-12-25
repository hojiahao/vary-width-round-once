#pragma once

#include "residue.hpp"
#include "../../src/cuda/gpu_direct_crt.cuh"
#include <optional>

namespace direct {
using exact::cpp_int;
using Fixed = __uint128_t;
constexpr int fractional_bits = 122;
constexpr Fixed unit = Fixed{1} << fractional_bits;

// M_t and its inverse depend on the complete prefix, not just on p_t.
struct Channel {
    unsigned p, inverse;
    Fixed reciprocal;
    unsigned remainder;
};

inline const std::vector<Channel>& plan(int count) {
    static const auto prefixes = [] {
        const auto& m = residue::moduli();
        if (m.prime.size() > 54) throw std::logic_error("recheck fixed-point range");
        std::vector<std::vector<Channel>> plans(m.product.size());
        for (int q = 1; q <= residue::max_channels(); ++q) {
            for (int t = 0; t < q; ++t) {
                const unsigned p = m.prime[t];
                const unsigned rem = static_cast<unsigned>((m.product[q] / p) % p);
                unsigned inv = 1;
                while (inv < p && inv * rem % p != 1) ++inv;
                if (inv == p) throw std::logic_error("non-coprime moduli");
                plans[q].push_back({p, inv, unit / p, static_cast<unsigned>(unit % p)});
            }
        }
        return plans;
    }();
    return prefixes.at(count);
}

struct Interval {
    Fixed lower = 0;
    unsigned width = 0;

    void add(const Channel& c, unsigned normalized_residue) {
        const unsigned u = normalized_residue * c.inverse % c.p;
        const unsigned correction = u * c.remainder;
        // Exact floor(u * unit / p) without forming the 130-bit numerator.
        lower += u * c.reciprocal + correction / c.p;
        width += correction % c.p != 0;
    }

    std::optional<double> certify(const cpp_int& product, int exponent) const {
        const Fixed upper = lower + width;
        const Fixed half = unit / 2;
        const Fixed k = (lower + half) / unit;
        if (lower % unit == half || upper % unit == half || (upper + half) / unit != k)
            return std::nullopt;
        const Fixed center = k * unit;
        if (lower == center && upper == center) return 0.0;
        if (lower <= center && center <= upper) return std::nullopt;
        // Subtract in signed, arbitrary precision. No binary64 division or
        // double rounding of the endpoints is allowed.
        const cpp_int base = cpp_int(lower) - cpp_int(center);
        const double lo = exact::round_binary(base * product, exponent - fractional_bits);
        const double hi = exact::round_binary((base + width) * product, exponent - fractional_bits);
        if (exact::bits(lo) != exact::bits(hi)) return std::nullopt;
        return lo;
    }
};

#if OZAKI_ENABLE_DIRECT_CRT
inline const ozgpu::DirectTables& device_tables() {
    static const auto tables = [] {
        ozgpu::DirectTables out{};
        if (!ozgpu::build_direct_tables(out, residue::moduli().prime.data(), residue::max_channels()))
            throw std::logic_error("unexpected device basis");
        return out;
    }();
    return tables;
}

inline std::vector<unsigned> words(const cpp_int& product) {
    std::vector<unsigned> result;
    boost::multiprecision::export_bits(product, std::back_inserter(result), 32, false);
    return result;
}
#endif

// Run the same host/device functions as the CUDA kernel beside the unbounded
// integer oracle. A discrepant fallback decision is also a test failure.
struct Audit {
    int q;
    Interval reference{};
#if OZAKI_ENABLE_DIRECT_CRT
    ozgpu::DirectInterval device{};
#endif

    void add(int t, unsigned r) {
        const auto& c = plan(q)[t];
        reference.add(c, r);
#if OZAKI_ENABLE_DIRECT_CRT
        device.add(device_tables(), q, t, c.p, r);
        if (reference.lower != device.lower || reference.width != device.width)
            throw std::runtime_error("fixed-width accumulation mismatch");
#endif
    }

    std::optional<double> certify(int exponent) const {
        const auto& product = residue::moduli().product[q];
        const auto result = reference.certify(product, exponent);
#if OZAKI_ENABLE_DIRECT_CRT
        const auto limbs = words(product);
        unsigned long long bits;
        const bool accepted = device.certify(limbs.data(), static_cast<int>(limbs.size()), exponent, bits);
        if (accepted != result.has_value() || (accepted && bits != exact::bits(*result)))
            throw std::runtime_error("fixed-width certificate mismatch");
#endif
        return result;
    }
};

struct Counters {
    unsigned direct = 0, garner = 0, wide = 0, zero_plan = 0;
};

inline double dot(const residue::Row& a, const residue::Row& b, int q, Counters& counters) {
    if (a.integers.size() != b.integers.size()) throw std::invalid_argument("dot length mismatch");
    if (q == -1) {
        ++counters.wide;
        return residue::dot(a, b, q);
    }
    const int need = residue::channels(a.bits, b.bits, a.integers.size());
    if (need < 0 || q < need || q > residue::max_channels())
        throw std::invalid_argument("uncertified prefix");
    if (!need) {
        ++counters.zero_plan;
        return 0.0;
    }
    const auto& channels = plan(q);
    Audit bounds{q};
    for (int t = 0; t < q; ++t) {
        const auto& c = channels[t];
        const int r = residue::residue_dot(a.planes.at(t), b.planes.at(t), c.p);
        bounds.add(t, r);
    }
    const auto value = bounds.certify(a.scale + b.scale);
    if (value) {
        ++counters.direct;
        return *value;
    }
    ++counters.garner;
    return residue::dot(a, b, q);
}
} // namespace direct
