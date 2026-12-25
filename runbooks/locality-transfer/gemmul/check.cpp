// Build beside libgemmul.so with
// c++ -O2 check.cpp -L. -lgemmul -Wl,-rpath,'$ORIGIN' -o check
#include <cstdio>
#include <limits>
#include <vector>

extern "C" int compute(int, int, int, const double*, const double*, double*, int);

bool check_shape(int m, int n, int k) {
    // Exact signed integers make any mismatch unambiguous. Rectangular shapes
    // expose transpose errors that go unnoticed on symmetric Gram products.
    std::vector<double> a(m * k), bt(n * k), expected(m * n);
    for (int i = 0; i < m * k; ++i) a[i] = (7 * i + i / k) % 17 - 8;
    for (int j = 0; j < n * k; ++j) bt[j] = (5 * j + j / k) % 13 - 6;
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j)
            for (int t = 0; t < k; ++t)
                expected[i * n + j] += a[i * k + t] * bt[j * k + t];

    for (int mode = 0; mode < 4; ++mode) {
        std::vector<double> c(m * n, std::numeric_limits<double>::quiet_NaN());
        int status = compute(m, n, k, a.data(), bt.data(), c.data(), mode);
        if (status != 0 || c != expected) {
            std::fprintf(stderr, "GEMMul8 failure m=%d n=%d k=%d mode=%d status=%d\n",
                         m, n, k, mode, status);
            return false;
        }
    }
    return true;
}

int main() {
    if (!check_shape(7, 13, 29) || !check_shape(257, 33, 259) ||
        !check_shape(35, 7, 19)) return 1;
    std::puts("All four GEMMul8 modes passed three rectangular integer products.");
}
