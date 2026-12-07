#pragma once
#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace ozsegment {
// Exact nonnegative scaled input magnitude, mantissa odd when nonzero.
struct Magnitude {
    std::uint64_t mantissa{};
    int shift{};
};

inline Magnitude scaled(std::uint64_t raw, int row_scale) {
    if (!raw) return {};
    const int field = raw >> 52;
    if (field >= 2047) throw std::invalid_argument("finite operands required");
    std::uint64_t mantissa = raw & ((1ULL << 52) - 1);
    if (field) mantissa |= 1ULL << 52;
    const int zeros = __builtin_ctzll(mantissa);
    const int shift = (field ? field - 1075 : -1074) + zeros - row_scale;
    if (shift < 0) throw std::logic_error("noninteger segment maximum");
    return {mantissa >> zeros, shift};
}

inline bool less(Magnitude a, Magnitude b) {
    if (!a.mantissa || !b.mantissa) return !a.mantissa && b.mantissa;
    const int za = __builtin_clzll(a.mantissa), zb = __builtin_clzll(b.mantissa);
    const int top_a = a.shift + 63 - za, top_b = b.shift + 63 - zb;
    if (top_a != top_b) return top_a < top_b;
    return (a.mantissa << za) < (b.mantissa << zb);
}

template <std::size_t L>
inline bool add_word(std::array<std::uint32_t,L>& words, std::size_t i, std::uint64_t add) {
    while (add) {
        if (i >= L) return false;
        const std::uint64_t sum = words[i] + (add & 0xffffffffULL);
        words[i++] = static_cast<std::uint32_t>(sum);
        add = (add >> 32) + (sum >> 32);
    }
    return true;
}

// Add 2 * length * a * b. Overflow in this positive sum implies that the
// available modulus basis cannot certify the rectangle.
template <std::size_t L>
inline bool add_bound(std::array<std::uint32_t,L>& words, int length, Magnitude a, Magnitude b) {
    if (!a.mantissa || !b.mantissa) return true;
    auto product = static_cast<unsigned __int128>(a.mantissa) * b.mantissa;
    const int shift = a.shift + b.shift + 1;
    const int offset = shift % 32;
    std::size_t index = shift / 32;
    std::uint64_t carry = 0;
    while (product || carry) {
        const auto part = static_cast<std::uint32_t>(product);
        const std::uint64_t t = static_cast<std::uint64_t>(part) * length + carry;
        const std::uint64_t word = static_cast<std::uint32_t>(t);
        if (!add_word(words,index,word << offset)) return false;
        product >>= 32;
        carry = t >> 32;
        ++index;
    }
    return true;
}

inline int boundary(int s, int k, int segments) {
    return static_cast<int>(static_cast<std::int64_t>(s) * k / segments);
}

template <std::size_t Q, std::size_t L>
int channels(const Magnitude* left, const Magnitude* right, int segments, int k,
             const unsigned (&products)[Q][L]) {
    std::array<std::uint32_t,L> bound{};
    for (int s = 0; s < segments; ++s) {
        const int length = boundary(s+1,k,segments) - boundary(s,k,segments);
        if (!add_bound(bound,length,left[s],right[s])) return -1;
    }
    bool zero = true;
    for (auto word : bound) zero &= word == 0;
    if (zero) return 0;
    if (static_cast<std::int64_t>(k)*125*125 > std::numeric_limits<int>::max()) return -1;
    for (std::size_t q=1; q<Q; ++q) {
        for (int i=static_cast<int>(L)-1; i>=0; --i) {
            if (products[q][i] > bound[i]) return static_cast<int>(q);
            if (products[q][i] < bound[i]) break;
        }
    }
    return -1;
}
} // namespace ozsegment
