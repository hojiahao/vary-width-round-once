// Inverse-norm certificate for a square binary64 linear system. Compile with
// -frounding-math -fno-fast-math -ffp-contract=off and gradual underflow.
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>
#pragma STDC FENV_ACCESS ON

extern "C" int certify_linear(int n, const double* a, const double* r,
                              const double* ra, const double* x, const double* b,
                              double* lo, double* hi, double* bounds) {
    const int original = std::fegetround();
    if (original < 0 || n <= 0) return 1;
    auto finish = [&](int result) { return std::fesetround(original) ? 1 : result; };
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> residual_hi(n);
    double q = 0.0, rnorm = 0.0, residual = 0.0;
    if (std::fesetround(FE_UPWARD)) return 1;
    for (int i = 0; i < n; ++i) {
        double row = 0.0, rrow = 0.0, res_hi = b[i];
        for (int j = 0; j < n; ++j) {
            const auto k = std::size_t(i) * n + j;
            const double v = ra[k], id = double(i == j);
            if (!std::isfinite(v)) return finish(2);
            row += std::max(id - std::nextafter(v,-inf), std::nextafter(v,inf) - id);
            rrow += std::abs(r[k]);
            res_hi += (-a[k]) * x[j];
        }
        q = std::max(q,row);
        rnorm = std::max(rnorm,rrow);
        residual_hi[i] = res_hi;
    }
    if (std::fesetround(FE_DOWNWARD)) return finish(1);
    volatile double denominator = 1.0 - q;
    if (!(denominator > 0)) return finish(3);
    for (int i = 0; i < n; ++i) {
        double res_lo = b[i];
        for (int j = 0; j < n; ++j) res_lo += (-a[std::size_t(i)*n+j]) * x[j];
        residual = std::max(residual,std::max(std::abs(res_lo),std::abs(residual_hi[i])));
    }
    if (std::fesetround(FE_UPWARD)) return finish(1);
    const double radius = (rnorm * residual) / denominator;
    if (!std::isfinite(radius)) return finish(2);
    for (int i = 0; i < n; ++i) {
        hi[i] = x[i] + radius;
        lo[i] = -(-x[i] + radius);
    }
    bounds[0] = q; bounds[1] = rnorm; bounds[2] = residual; bounds[3] = radius;
    return finish(0);
}
