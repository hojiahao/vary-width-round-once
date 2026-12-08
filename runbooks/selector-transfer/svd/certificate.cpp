// Bound errors in a computed thin SVD. Compile with -frounding-math -ffp-contract=off.
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <limits>

namespace {
constexpr double infinity = std::numeric_limits<double>::infinity();

// One neighbor on each side encloses the exact dot product that rounded to z.
// When z is zero this also encloses a nonzero dot product that underflowed.
double cell_radius(double z) {
    return std::max(std::nextafter(z, infinity) - z, z - std::nextafter(z, -infinity));
}

// Under FE_UPWARD both signed differences bound the absolute difference.
double difference(double a, double b) {
    return a >= b ? a - b : b - a;
}

double gram_error(int n, const double* gram) {
    double square = 0;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            const double z = gram[std::size_t(i)*n+j];
            const double bound = difference(z, i == j ? 1.0 : 0.0) + cell_radius(z);
            square += bound * bound;
        }
    }
    return std::sqrt(square);
}
}

extern "C" int svd_enclose(int m, int n, const double* a, const double* s,
                           const double* us, const double* gram_u, const double* gram_v,
                           const double* reconstruction, double* low, double* high,
                           double* bounds) {
    const int original_mode = std::fegetround();
    if (original_mode < 0 || std::fesetround(FE_UPWARD)) return 1;
    const double eu = gram_error(n, gram_u);
    const double ev = gram_error(n, gram_v);
    double squared_residual = 0, squared_scale_error = 0;
    for (std::size_t i = 0; i < std::size_t(m)*n; ++i) {
        const double z = reconstruction[i];
        const double residual = difference(a[i], z) + cell_radius(z);
        squared_residual += residual * residual;
        const double error = cell_radius(us[i]);
        squared_scale_error += error * error;
    }
    const double residual = std::sqrt(squared_residual);
    const double scale_error = std::sqrt(squared_scale_error);
    const double vnorm = std::sqrt(1.0 + ev);
    const double radius = residual + scale_error * vnorm + s[0] * (eu * vnorm + ev);
    const bool valid = eu < 1.0 && ev < 1.0 && std::isfinite(radius);
    if (valid) {
        for (int j = 0; j < n; ++j) {
            high[j] = s[j] + radius;
            // With upward rounding, -(radius - s[j]) rounds the lower endpoint down.
            low[j] = std::max(0.0, -(radius - s[j]));
        }
        bounds[0] = eu; bounds[1] = ev; bounds[2] = residual;
        bounds[3] = scale_error; bounds[4] = radius;
    }
    if (std::fesetround(original_mode)) return 2;
    return valid ? 0 : 3;
}
