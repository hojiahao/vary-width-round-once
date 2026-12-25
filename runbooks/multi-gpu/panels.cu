#include "gpu_methods.cuh"
#include "problem.hpp"

#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>

namespace {
using ozbench::detail::Buffer;
using ozbench::detail::cuda_check;
using Clock = std::chrono::steady_clock;

std::size_t free_bytes() {
    std::size_t free, total;
    cuda_check(cudaMemGetInfo(&free, &total), "read GPU memory");
    return free;
}

// Upper bound on the two int8 panel packs and the int32 residue tensor.
// Dense arrays, width metadata and vendor workspace are separate.
std::size_t scratch_bound(int n, int panel) {
    const std::size_t p = std::min(panel, (n + 15) / 16 * 16);
    const std::size_t k = (n + 31) / 32 * 32;
    return ozgpu::max_q * (2 * p * k + 4 * p * p);
}

void preflight(int n) {
    cuda_check(cudaSetDevice(0), "select GPU");
    cudaDeviceProp gpu{};
    cuda_check(cudaGetDeviceProperties(&gpu, 0), "read device properties");
    char bus[32]{};
    cuda_check(cudaDeviceGetPCIBusId(bus, sizeof(bus), 0), "read PCI bus ID");
    const auto free = free_bytes();
    const auto required = 3 * std::size_t(n) * n * sizeof(double) + scratch_bound(n, 4096)
                        + (2ULL << 30);
    std::cout << "rank,bus,name,compute_capability,free_bytes,required_bytes\n"
              << "0," << bus << ',' << gpu.name << ',' << gpu.major << gpu.minor
              << ',' << free << ',' << required << std::endl;
    if (free < required) throw std::runtime_error("insufficient free VRAM for the panel study");
}

struct Timing {
    double product_ms;
    std::size_t free_before, free_warm;
    int batches;
};

struct Resident {
    Buffer<double> a, bt, out;
    explicit Resident(const Problem& problem) {
        const auto words = problem.a.size();
        a.reserve(words);
        bt.reserve(words);
        out.reserve(words);
        cuda_check(cudaMemcpy(a.value, problem.a.data(), words * sizeof(double),
                              cudaMemcpyHostToDevice), "upload A");
        cuda_check(cudaMemcpy(bt.value, problem.bt.data(), words * sizeof(double),
                              cudaMemcpyHostToDevice), "upload B transpose");
        cuda_check(cudaDeviceSynchronize(), "finish upload");
    }

    Timing measure(int n, int panel, Matrix& result) {
        // Only one engine is resident. Destroy its workspace before changing
        // the cap, then warm the next engine before starting the clock.
        const auto before = free_bytes();
        ozbench::GpuMethods engine(n, n, n, std::numeric_limits<int>::max(), panel);
        auto product = [&] {
            engine.run(ozbench::Method::automatic_joint, a.value, bt.value, out.value);
            cuda_check(cudaDeviceSynchronize(), "finish product");
        };
        product();
        const auto warm = free_bytes();
        const auto bytes = result.size() * sizeof(double);
        cuda_check(cudaMemset(out.value, panel == 2048 ? 0xff : 0x7f, bytes), "poison output");
        cuda_check(cudaDeviceSynchronize(), "finish output initialization");
        const auto start = Clock::now();
        product();
        const auto elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start);
        cuda_check(cudaMemcpy(result.data(), out.value, bytes, cudaMemcpyDeviceToHost),
                   "read panel output");
        return {elapsed.count(), before, warm, engine.batch_calls()};
    }
};

void run(const Problem& problem, int reps) {
    const int n = problem.n;
    Resident resident(problem);
    Matrix small(problem.a.size()), large(problem.a.size());
    std::ofstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.open("timing.csv");
    out << "n,rep,position,panel,product_ms,dense_bytes,scratch_bound_bytes,"
           "free_before,free_warm,batches,exact_dots,compared_entries\n"
        << std::fixed << std::setprecision(6);
    for (int rep = 0; rep < reps; ++rep) {
        const int order[] = {rep % 2 ? 4096 : 2048, rep % 2 ? 2048 : 4096};
        Timing timings[2];
        for (int i = 0; i < 2; ++i)
            timings[i] = resident.measure(n, order[i], order[i] == 2048 ? small : large);
        problem.compare(small, large);
        for (int i = 0; i < 2; ++i) {
            const auto& t = timings[i];
            out << n << ',' << rep << ',' << i+1 << ',' << order[i] << ',' << t.product_ms << ','
                << 3 * small.size() * sizeof(double) << ',' << scratch_bound(n, order[i]) << ','
                << t.free_before << ',' << t.free_warm << ',' << t.batches << ','
                << problem.witnesses.size() << ',' << small.size() << '\n';
        }
        out.flush();
        std::cerr << "verified " << n << " panel pair " << rep + 1 << '/' << reps << '\n';
    }
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 2 && argc != 5) throw std::invalid_argument("panels n [seed repetitions sha256]");
        const int n = std::stoi(argv[1]);
        if (n != 65 && n != 8192 && n != 16384 && n != 32768)
            throw std::invalid_argument("unsupported panel case");
        preflight(n);
        if (argc == 5) {
            const int repetitions = std::stoi(argv[3]);
            if (repetitions < 1) throw std::invalid_argument("expected positive repetition count");
            run(Problem(n, std::stoul(argv[2]), argv[4]), repetitions);
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
