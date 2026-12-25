#pragma once
#include "wide_base.cuh"

// Directed I - R*A epilogue from the C-XSC replay. The joint planner and
// integer recovery run before this step. Exact zero is [-0,+0] in C-XSC.

namespace outward {
constexpr unsigned long long sign_bit = 1ULL << 63;
constexpr unsigned long long infinity = 0x7ff0000000000000ULL;
constexpr int unit_index = 2148;
__device__ inline void add_one(unsigned* positive) {
    ozwide::addword(positive,unit_index / 32,1u << (unit_index % 32));
}

__device__ inline void store(const unsigned long long lo, const unsigned long long hi, double* pair) {
    pair[0] = __longlong_as_double(static_cast<long long>(lo));
    pair[1] = __longlong_as_double(static_cast<long long>(hi));
}

// Positive and negative contributions are exact unsigned multiples of 2^-2148.
__device__ inline void enclose(unsigned* pos, const unsigned* neg, double* pair) {
    int cmp = 0;
    for (int w = ozwide::limbs-1; w >= 0; --w) {
        if (pos[w] != neg[w]) { cmp = pos[w] > neg[w] ? 1 : -1; break; }
    }
    if (!cmp) { store(sign_bit,0,pair); return; }
    unsigned borrow = 0;
    for (int w = 0; w < ozwide::limbs; ++w) {
        const unsigned a = cmp > 0 ? pos[w] : neg[w];
        const unsigned b = cmp > 0 ? neg[w] : pos[w];
        const unsigned next = a < b || (a == b && borrow);
        pos[w] = a-b-borrow;
        borrow = next;
    }
    int word = ozwide::limbs - 1;
    while (!pos[word]) --word;
    const int top = 32*word + 31 - __clz(pos[word]);
    const int exponent = top - unit_index;
    unsigned long long lower = infinity-1, upper = infinity;
    if (exponent <= 1023) {
        const int drop = exponent < -1022 ? unit_index-1074 : top-52;
        unsigned long long kept = 0;
        for (int bit = top; bit >= drop; --bit) kept = (kept<<1) | ozwide::bit(pos,bit);
        lower = exponent < -1022 ? kept : ((static_cast<unsigned long long>(exponent+1023)<<52)
                                          | (kept-(1ULL<<52)));
        bool remainder = false;
        for (int w = 0; w < drop/32; ++w) remainder |= pos[w]!=0;
        const unsigned mask = (1U<<(drop%32))-1U;
        remainder |= (pos[drop/32]&mask)!=0;
        upper = lower + remainder;
    }
    if (cmp > 0) store(lower,upper,pair);
    else store(sign_bit|upper, sign_bit|lower,pair);
}

__device__ inline void residue(const unsigned* x, int used, int exponent,
                              bool negative, bool diagonal, double* pair) {
    unsigned positive[ozwide::limbs]{}, negative_acc[ozwide::limbs]{};
    if (diagonal) add_one(positive);
    unsigned* side = negative ? positive : negative_acc;
    const int shift = exponent + unit_index, base=shift/32, sub=shift%32;
    for(int w=0;w<used;++w) {
        ozwide::addword(side,base+w,x[w]<<sub);
        if(sub) ozwide::addword(side,base+w+1,x[w]>>(32-sub));
    }
    enclose(positive,negative_acc,pair);
}
}
