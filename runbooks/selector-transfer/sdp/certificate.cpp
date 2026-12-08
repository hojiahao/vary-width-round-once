// Bounds for the SDPLIB max-cut relaxation from correctly rounded Gram matrices.
// Build with -fno-fast-math -ffp-contract=off and gradual underflow.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

namespace {
constexpr double infinity = std::numeric_limits<double>::infinity();
double down(double x) { return std::nextafter(x, -infinity); }
double up(double x) { return std::nextafter(x, infinity); }
}

extern "C" int enclose_maxcut_sdp(int n, const double* cost, const double* y,
                                  const double* primal_gram, const double* dual_gram,
                                  double* bounds) {
    if (n <= 0) return 1;
    double objective_lo = 0.0;
    double norm_hi = 0.0;
    double dual_objective_hi = 0.0;
    for (int i = 0; i < n; ++i) {
        const auto diagonal = std::size_t(i) * n + i;
        if (!(up(primal_gram[diagonal]) <= 1.0) || !std::isfinite(y[i])) return 2;
        dual_objective_hi = up(dual_objective_hi + y[i]);
        double row_sum_hi = 0.0;
        for (int j = 0; j < n; ++j) {
            const auto index = std::size_t(i)*n + j;
            const double c = cost[index], g = primal_gram[index], z = dual_gram[index];
            if (!std::isfinite(c) || !std::isfinite(g) || !std::isfinite(z)) return 3;
            if (c != 0.0) {
                // The feasible primal has unit diagonal exactly.
                const double x = i == j ? 1.0 : (c > 0.0 ? down(g) : up(g));
                objective_lo = down(objective_lo + down(c*x));
            }
            const double dual_diagonal = i == j ? y[i] : 0.0;
            const double residual_lo = down(down(dual_diagonal-c) - up(z));
            const double residual_hi = up(up(dual_diagonal-c) - down(z));
            row_sum_hi = up(row_sum_hi + std::max(-residual_lo, residual_hi));
        }
        norm_hi = std::max(norm_hi, row_sum_hi);
    }
    const double upper = up(dual_objective_hi + up(n*norm_hi));
    if (!std::isfinite(objective_lo) || !std::isfinite(upper) || upper < objective_lo) return 4;
    bounds[0] = objective_lo;
    bounds[1] = upper;
    bounds[2] = norm_hi;
    return 0;
}
