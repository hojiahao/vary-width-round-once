#pragma once
#include <linsys.hpp>

extern "C" const char* directed_certificate(int, const double*, const double*, double*);

namespace {
struct Run {
    bool gpu = false;
    const char* plan = "sparse-column";
    rmatrix inverse;
    imatrix bounds;
    ivector solution;
    double total_ms = 0, inverse_ms = 0, certificate_ms = 0;
};

// LinSolve has a fixed public signature. Only the controlling thread calls it.
Run* active_run = nullptr;

void paired_certificate(const rmatrix& inverse, const rmatrix& matrix, imatrix& bounds) {
    if (!active_run->gpu) {
        certificate(inverse, matrix, bounds);
        return;
    }
    const double start = omp_get_wtime();
    const int n = RowLen(matrix);
    const auto entries = std::size_t(n) * n;
    {
        std::vector<double> r(entries), at(entries), endpoints(2 * entries);
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                r[i*n+j] = _double(inverse[i+1][j+1]);
                at[i*n+j] = _double(matrix[j+1][i+1]);
            }
        }
        active_run->plan = directed_certificate(n, r.data(), at.data(), endpoints.data());
        #pragma omp parallel
        {
            #pragma omp single
            workers = omp_get_num_threads();
            #pragma omp for schedule(static)
            for (int i = 0; i < n; ++i) {
                for (int j = 0; j < n; ++j) {
                    const auto* pair = endpoints.data() + 2 * (i*n+j);
                    bounds[i+1][j+1] = interval(pair[0], pair[1]);
                }
            }
        }
    }
    certificate_ms = 1000 * (omp_get_wtime() - start);
}

void measure(Run& run, const rmatrix& matrix, const rvector& rhs) {
    int error = -1;
    workers = 0;
    inverse_ms = certificate_ms = 0;
    active_run = &run;
    const double start = omp_get_wtime();
    LinSolve(matrix, rhs, run.solution, error);
    run.total_ms = 1000 * (omp_get_wtime() - start);
    active_run = nullptr;
    run.inverse_ms = inverse_ms;
    run.certificate_ms = certificate_ms;
    if (error || inverse_ms <= 0 || certificate_ms <= 0)
        throw std::runtime_error("LinSolve failed, return code " + std::to_string(error));
    if (workers != omp_get_max_threads() || workers != scipy_openblas_get_num_threads())
        throw std::runtime_error("OpenBLAS or OpenMP used an unexpected number of threads");
}

bool differs(double a, double b) {
    return std::memcmp(&a, &b, sizeof(a)) != 0;
}

void solve_pairs(const rmatrix& matrix, int repeats, const std::string& prefix) {
    const int n = RowLen(matrix);
    rvector rhs(n);
    rhs = 0.0;
    rhs[1] = 1.0;
    std::cout << "n,rep,first,omp_threads,blas_threads,gpu_plan,"
                 "cpu_ms,cpu_inverse_ms,cpu_certificate_ms,gpu_ms,gpu_inverse_ms,gpu_certificate_ms,"
                 "inverse_differences,certificate_endpoints,certificate_differences,solution_endpoints,"
                 "solution_differences\n";
    for (int rep = -1; rep < repeats; ++rep) {
        Run cpu, gpu;
        gpu.gpu = true;
        const bool cpu_first = rep % 2 == 0;
        measure(cpu_first ? cpu : gpu, matrix, rhs);
        measure(cpu_first ? gpu : cpu, matrix, rhs);

        // Compare the exact binary64 inverses and both directed endpoints at
        // every coordinate, including signed zeros. No sampling or tolerance.
        std::uint64_t inverse_diff = 0, cert_diff = 0, solution_diff = 0;
        #pragma omp parallel for reduction(+:inverse_diff,cert_diff) schedule(static)
        for (int i = 1; i <= n; ++i) {
            for (int j = 1; j <= n; ++j) {
                inverse_diff += differs(_double(cpu.inverse[i][j]), _double(gpu.inverse[i][j]));
                cert_diff += differs(_double(Inf(cpu.bounds[i][j])), _double(Inf(gpu.bounds[i][j])));
                cert_diff += differs(_double(Sup(cpu.bounds[i][j])), _double(Sup(gpu.bounds[i][j])));
            }
        }
        std::ofstream out(prefix + "-" + std::to_string(rep) + ".bin", std::ios::binary);
        out.exceptions(std::ios::failbit | std::ios::badbit);
        for (int i = 1; i <= n; ++i) {
            const double pair[] = {_double(Inf(cpu.solution[i])), _double(Sup(cpu.solution[i])),
                                   _double(Inf(gpu.solution[i])), _double(Sup(gpu.solution[i]))};
            solution_diff += differs(pair[0], pair[2]);
            solution_diff += differs(pair[1], pair[3]);
            if (!std::isfinite(pair[0]) || !std::isfinite(pair[1]) || pair[1] < pair[0])
                throw std::runtime_error("invalid solution interval");
            out.write(reinterpret_cast<const char*>(pair), sizeof(pair));
        }
        out.close();
        std::cout << n << ',' << rep << ',' << (cpu_first ? "cpu" : "gpu") << ',' << workers
                  << ',' << scipy_openblas_get_num_threads() << ',' << gpu.plan << ','
                  << cpu.total_ms << ',' << cpu.inverse_ms << ',' << cpu.certificate_ms << ','
                  << gpu.total_ms << ',' << gpu.inverse_ms << ',' << gpu.certificate_ms << ','
                  << inverse_diff << ',' << 2LL*n*n << ',' << cert_diff << ',' << 2*n << ','
                  << solution_diff << std::endl;
        if (inverse_diff || cert_diff || solution_diff)
            throw std::runtime_error("paired solve failed bitwise verification");
    }
}
} // namespace
