// Local comparison port. Keep the upstream 39 radix-2^52 accumulator
// and its input range. Normalize once, then round its magnitude to even.
double Round(long* bins) {
    const long mask = (1L << digits) - 1;
    long carry = 0;
    for (int i = 0; i < BIN_COUNT; ++i) {
        const long low = (bins[i] & mask) + carry;
        carry = (bins[i] >> digits) + (low >> digits);
        bins[i] = low & mask;
    }
    const int negative = carry < 0;
    if (negative) {
        long increment = 1;
        for (int i = 0; i < BIN_COUNT; ++i) {
            const long magnitude = (mask - bins[i]) + increment;
            bins[i] = magnitude & mask;
            increment = magnitude >> digits;
        }
        carry = ~carry + increment;
    }
    int i = BIN_COUNT;
    if (!carry) {
        while (i > 0 && !bins[i - 1]) --i;
        if (!i) return 0.;
        --i;
    }
    const ulong high = (ulong)(i == BIN_COUNT ? carry : bins[i]);
    const int top = i * digits + 63 - (int)clz(high);
    // With f_words=20 the least retained bit is 2^-1040, above the
    // subnormal quantum. At most two contiguous bins supply 53 bits.
    const int cut = top > 52 ? top - 52 : 0;
    const int word = cut / digits, offset = cut % digits;
    const ulong next = (ulong)(word + 1 == BIN_COUNT ? carry : bins[word + 1]);
    ulong significand = ((ulong)bins[word] >> offset) | (next << (digits - offset));
    if (cut > 0) {
        const int guard_word = (cut - 1) / digits;
        const long guard = 1L << ((cut - 1) % digits);
        long sticky = bins[guard_word] & (guard - 1);
        for (int j = 0; j < guard_word; ++j) sticky |= bins[j];
        if ((bins[guard_word] & guard) && (sticky || (significand & 1))) ++significand;
    }
    const double result = ldexp((double)significand, cut - f_words * digits);
    return negative ? -result : result;
}
