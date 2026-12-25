#pragma once

#include <cstdint>
#include <string>
#include <vector>

using Matrix = std::vector<double>;

struct Stripe {
    int first, rows;
};

// Assign contiguous output rows. Every worker keeps all K terms of each dot.
inline Stripe stripe(int n, int devices, int rank) {
    const int first = n * rank / devices;
    return {first, n * (rank + 1) / devices - first};
}

struct Problem {
    int n;
    Matrix a, bt;
    struct Witness {
        std::uint64_t index, bits;
    };
    std::vector<Witness> witnesses;

    Problem(int order, unsigned seed, const std::string& expected_digest);
    void check(const Matrix& result) const;
    void compare(const Matrix& single, const Matrix& dual) const;
};
