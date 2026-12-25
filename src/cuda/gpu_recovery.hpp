#pragma once

#if defined(__CUDACC__)
#define OZAKI_RECOVERY_INLINE __host__ __device__ __forceinline__
#else
#define OZAKI_RECOVERY_INLINE inline
#endif

namespace ozgpu {

// p in [2, 251], radix = 2^32 mod p, reciprocal = floor(2^32 / p).
// The same arithmetic is exercised by the CPU oracle and the CUDA kernel.
struct GarnerModulus {
    unsigned p, radix, reciprocal;

    OZAKI_RECOVERY_INLINE unsigned reduce(unsigned x) const {
#if defined(__CUDA_ARCH__)
        const unsigned estimate = __umulhi(x, reciprocal);
#else
        const unsigned estimate = static_cast<unsigned>(
            (static_cast<unsigned long long>(x) * reciprocal) >> 32);
#endif
        // The estimated quotient can undershoot by at most one for x < 2^32.
        const unsigned remainder = x - estimate * p;
        return remainder < p ? remainder : remainder - p;
    }

    OZAKI_RECOVERY_INLINE unsigned normalize(int value) const {
        // Negation in unsigned arithmetic also handles INT_MIN.
        const unsigned bits = static_cast<unsigned>(value);
        const unsigned rem = reduce(value < 0 ? 0U - bits : bits);
        return value < 0 && rem ? p - rem : rem;
    }

    OZAKI_RECOVERY_INLINE unsigned append(unsigned prefix, unsigned word) const {
        const unsigned sum = prefix * radix + word;
        // One carry contributes radix modulo p. After overflow the low
        // word is below 250^2, so adding the correction cannot wrap again.
        return reduce(sum < word ? sum + radix : sum);
    }

    OZAKI_RECOVERY_INLINE unsigned digit(const unsigned* words, int used, int value,
                                         unsigned inverse) const {
        unsigned previous = 0;
        for (int j = used - 1; j >= 0; --j) previous = append(previous, words[j]);
        return reduce((normalize(value) + p - previous) * inverse);
    }
};

} // namespace ozgpu

#undef OZAKI_RECOVERY_INLINE
