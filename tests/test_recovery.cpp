#define OZAKI_ENABLE_DIRECT_CRT 1
#include "gpu_direct_crt.cuh"
#include "gpu_recovery.hpp"
#include "residue.hpp"

#include <array>
#include <climits>
#include <iostream>
#include <random>
#include <stdexcept>

namespace {
using exact::cpp_int;
using Words = std::array<unsigned, 11>;

Words limbs(cpp_int number) {
    Words result{};
    for (auto& word : result) {
        word = static_cast<unsigned>(number & UINT_MAX);
        number >>= 32;
    }
    if (number != 0) throw std::logic_error("unexpected prefix width");
    return result;
}

ozgpu::GarnerModulus modulus(unsigned p) {
    const auto base = 1ULL << 32;
    return {p, unsigned(base % p), unsigned(base / p)};
}

void reduction_edges() {
    std::size_t checks = 0;
    for (const unsigned p : residue::moduli().prime) {
        const auto mod = modulus(p);
        for (int value : {INT_MIN, INT_MIN + 1, -257, -1, 0, 1, 257, INT_MAX}) {
            int expected = value % int(p);
            if (expected < 0) expected += p;
            if (mod.normalize(value) != unsigned(expected))
                throw std::logic_error("signed plane mismatch");
        }
        for (unsigned prev = 0; prev < p; ++prev) {
            const unsigned wrap = 0U - prev * mod.radix;
            for (unsigned word : {0U, 1U, UINT_MAX, wrap - 1, wrap, wrap + 1}) {
                const auto expected = ((static_cast<unsigned long long>(prev) << 32) | word) % p;
                if (mod.append(prev, word) != expected) throw std::logic_error("Horner carry");
                ++checks;
            }
        }
    }
    std::cout << "word_carry_cases=" << checks << '\n';
}

void check_prefixes() {
    const auto& basis = residue::moduli();
    ozgpu::DirectTables direct{};
    if (!ozgpu::build_direct_tables(direct, basis.prime.data(), int(basis.prime.size())))
        throw std::logic_error("invalid direct tables");
    std::mt19937 rng(20261225);
    unsigned checks = 0, certified = 0;
    for (int q = 1; q <= residue::max_channels(); ++q) {
        const auto& product = basis.product[q];
        const auto product_words = limbs(product);
        const int used = 1 + boost::multiprecision::msb(product) / 32;
        for (int trial = 0; trial < 256; ++trial) {
            cpp_int target = 0;
            for (int j = 0; j < used; ++j) target = (target << 32) + rng();
            target %= product;
            if (trial == 0) target = 0;
            if (trial == 1) target = 1;
            if (trial == 2) target = product - 1;
            if (trial == 3) target = (product - 1) / 2;
            if (2 * target == product) --target;  // strict signed recovery bound
            cpp_int recovered = 0;
            ozgpu::DirectInterval interval{};
            for (int t = 0; t < q; ++t) {
                const int p = basis.prime[t];
                const int residue = int(target % p);
                // Alternate signed representatives close to both INT32 limits.
                const int low = INT_MIN + (residue - INT_MIN % p + p) % p;
                const int high = INT_MAX - (INT_MAX % p - residue + p) % p;
                const auto words = limbs(recovered);
                const int used_before = 1 + boost::multiprecision::msb(basis.product[t]) / 32;
                const auto digit = modulus(p).digit(words.data(), used_before,
                                                    (trial + t) % 2 ? low : high, basis.inverse[t]);
                recovered += digit * basis.product[t];
                interval.add(direct, q, t, p, residue);
            }
            if (recovered != target) throw std::logic_error("Garner representative mismatch");
            if (2 * target > product) target -= product;
            const int exponent = int(rng() % 4195) - 2148;
            unsigned long long bits = 0;
            if (interval.certify(product_words.data(), used, exponent, bits)) {
                if (bits != exact::bits(exact::round_binary(target, exponent)))
                    throw std::logic_error("incorrect interval certificate");
                ++certified;
            }
            ++checks;
        }
    }
    if (!certified || certified == checks) throw std::logic_error("missing recovery branch");
    std::cout << "prefixes=" << residue::max_channels() << " checks=" << checks
              << " certified=" << certified << " fallback=" << checks - certified << '\n';
}
// Inject the largest signed tail covered by a radius on the CRT grid.
// Compare *both* endpoints to exact integer arithmetic at the same scale.
void check_repair() {
    const auto& basis = residue::moduli();
    ozgpu::DirectTables direct{};
    if (!ozgpu::build_direct_tables(direct, basis.prime.data(), int(basis.prime.size())))
        throw std::logic_error("invalid repair tables");
    std::mt19937 rng(20261226);
    int passes = 0, checks = 0;
    for (int q : {18,20,22}) {
        const auto& p = basis.product[q];
        const auto words = limbs(p);
        const int used = 1 + boost::multiprecision::msb(p)/32;
        for (int t=0; t<1024; ++t) {
            cpp_int head = 0;
            for (int i=0; i<used; ++i) head = (head << 32) + rng();
            head %= p;
            if (t % 16 == 0) head = 0;
            if (t % 16 == 1) head = p/2;
            ozgpu::DirectInterval z;
            for (int i=0; i<q; ++i)
                z.add(direct,q,i,basis.prime[i],unsigned(head % basis.prime[i]));
            if (2*head > p) head -= p;
            const auto d = 1ULL << (rng()%60);
            const int exponent = int(rng()%2500)-1350;
            unsigned long long bits;
            ++checks;
            if (!z.certify(words.data(),used,exponent,bits,d)) continue;
            for (int sign : {-1,1}) {
                const cpp_int value = (head << 122) + sign*p*d;
                if (bits != exact::bits(exact::round_binary(value,exponent-122)))
                    throw std::logic_error("repair enclosure missed an endpoint");
            }
            ++passes;
        }
    }
    if (!passes || passes == checks) throw std::logic_error("missing repair branch");
    std::cout << "repair_intervals=" << checks << " accepted=" << passes
              << " pending=" << checks-passes << '\n';
}
}  // namespace

int main() {
    reduction_edges();
    check_prefixes();
    check_repair();
}
