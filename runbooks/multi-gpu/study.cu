#include "gpu_methods.cuh"
#include "problem.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <omp.h>

namespace {
using ozbench::detail::Buffer;
using ozbench::detail::cuda_check;
using ozbench::GpuMethods;
using Clock = std::chrono::steady_clock;
constexpr int panel = 4096;

void select(int rank) {
    cuda_check(cudaSetDevice(rank), "select device");
}

// Each active card stores its rows of A and C and a complete B transpose.
std::size_t dense_bytes(int n, int devices, int rank) {
    if (rank >= devices) return 0;
    const int rows = stripe(n, devices, rank).rows;
    return (n + 2 * rows) * std::size_t(n) * sizeof(double);
}

void preflight(int n) {
    int count = 0;
    cuda_check(cudaGetDeviceCount(&count), "list devices");
    if (count != 2) throw std::runtime_error("expose exactly two GPUs with CUDA_VISIBLE_DEVICES");
    cudaDeviceProp gpu[2]{};
    std::cout << "rank,bus,name,compute_capability,free_bytes,required_bytes\n";
    for (int rank : {0, 1}) {
        select(rank);
        cuda_check(cudaGetDeviceProperties(&gpu[rank], rank), "read device properties");
        char bus[32]{};
        cuda_check(cudaDeviceGetPCIBusId(bus, sizeof(bus), rank), "read PCI bus ID");
        std::size_t free, total;
        cuda_check(cudaMemGetInfo(&free, &total), "read free memory");
        // Bound two packed operands plus INT32 residues at the full modulus count.
        // GPU 0 reuses its three dense buffers, but keeps both plans' workspaces hot.
        const std::size_t p = std::min(panel, (n + 15) / 16 * 16);
        const auto scratch = ozgpu::max_q * (2 * p * ((n + 31) / 32 * 32) + 4 * p * p);
        const auto dense = std::max(dense_bytes(n, 1, rank), dense_bytes(n, 2, rank));
        const auto required = dense + (rank ? 1 : 2) * scratch + (2ULL << 30);
        std::cout << rank << ',' << bus << ',' << gpu[rank].name << ',' << gpu[rank].major
                  << gpu[rank].minor << ',' << free << ',' << required << std::endl;
        if (free < required) throw std::runtime_error("insufficient free VRAM for the paired study");
    }
    if (std::strcmp(gpu[0].name, gpu[1].name) ||
        gpu[0].multiProcessorCount != gpu[1].multiProcessorCount ||
        gpu[0].totalGlobalMem != gpu[1].totalGlobalMem ||
        (gpu[0].pciBusID == gpu[1].pciBusID && gpu[0].pciDomainID == gpu[1].pciDomainID &&
         gpu[0].pciDeviceID == gpu[1].pciDeviceID))
        throw std::runtime_error("expected two distinct GPUs of the same model and size");
    omp_set_dynamic(0);
}

struct Card {
    int rank;
    Buffer<double> a, bt, c;
    std::unique_ptr<GpuMethods> full, split;

    Card(int device, int n) : rank(device) {
        select(rank);
        const int rows = stripe(n, 2, rank).rows;
        const auto max_rows = std::size_t(rank ? rows : n);
        a.reserve(max_rows * n);
        bt.reserve(std::size_t(n) * n);
        c.reserve(max_rows * n);
        const int no_slab = std::numeric_limits<int>::max();
        if (rank == 0) full = std::make_unique<GpuMethods>(n, n, n, no_slab, panel);
        split = std::make_unique<GpuMethods>(rows, n, n, no_slab, panel);
    }
    ~Card() { cudaSetDevice(rank); }  // Destroy handles and buffers in the owning context.
};

// The host observes a barrier after each phase. Report critical-path wall time
// (including host planning and dispatch), never a sum of device durations.
template<class Operation>
void on_cards(int devices, Operation op) {
    std::array<std::exception_ptr, 2> failures{};
#pragma omp parallel num_threads(devices)
    {
        const int rank = omp_get_thread_num();
        try {
            if (omp_get_num_threads() != devices)
                throw std::runtime_error("OpenMP could not start one worker per GPU");
            select(rank);
            op(rank);
            cuda_check(cudaDeviceSynchronize(), "synchronize phase");
        } catch (...) {
            failures[rank] = std::current_exception();
        }
    }
    for (const auto& failure : failures)
        if (failure) std::rethrow_exception(failure);
}

struct Timing {
    double upload, product, gather, total;
};

Timing measure(const Problem& problem, Card (&cards)[2], int devices, Matrix& output) {
    const int n = problem.n;
    const std::size_t row_bytes = std::size_t(n) * sizeof(double);
    on_cards(devices, [&](int rank) {
        const auto part = stripe(n, devices, rank);
        cuda_check(cudaMemset(cards[rank].c.value, devices == 1 ? 0xff : 0x7f, part.rows * row_bytes),
                   "poison output");
    });
    const auto begin = Clock::now();
    on_cards(devices, [&](int rank) {
        const auto part = stripe(n, devices, rank);
        const auto offset = std::size_t(part.first) * n;
        cuda_check(cudaMemcpy(cards[rank].a.value, problem.a.data() + offset, part.rows * row_bytes,
                              cudaMemcpyHostToDevice), "distribute A");
        cuda_check(cudaMemcpy(cards[rank].bt.value, problem.bt.data(), n * row_bytes,
                              cudaMemcpyHostToDevice), "replicate B transpose");
    });
    const auto ready = Clock::now();
    on_cards(devices, [&](int rank) {
        auto& card = cards[rank];
        auto& engine = devices == 1 ? card.full : card.split;
        engine->run(ozbench::Method::automatic_joint, card.a.value, card.bt.value, card.c.value);
    });
    const auto done = Clock::now();
    on_cards(devices, [&](int rank) {
        const auto part = stripe(n, devices, rank);
        const auto offset = std::size_t(part.first) * n;
        cuda_check(cudaMemcpy(output.data() + offset, cards[rank].c.value, part.rows * row_bytes,
                              cudaMemcpyDeviceToHost), "gather output");
    });
    const auto end = Clock::now();
    auto ms = [](Clock::duration elapsed) {
        return std::chrono::duration<double, std::milli>(elapsed).count();
    };
    return {ms(ready - begin), ms(done - ready), ms(end - done), ms(end - begin)};
}

// Free space can increase when other allocations disappear between snapshots.
std::array<std::int64_t, 2> free_bytes() {
    std::array<std::int64_t, 2> snapshot{};
    for (int rank : {0, 1}) {
        select(rank);
        std::size_t free, total;
        cuda_check(cudaMemGetInfo(&free, &total), "sample GPU memory around warmup");
        snapshot[rank] = static_cast<std::int64_t>(free);
    }
    return snapshot;
}

void warm_up(const Problem& problem, Card (&cards)[2], Matrix& single, Matrix& dual) {
    const auto before = free_bytes();
    measure(problem, cards, 1, single);
    const auto after_single = free_bytes();
    measure(problem, cards, 2, dual);
    const auto after_both = free_bytes();
    problem.compare(single, dual);

    std::ofstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.open("memory.csv");
    out << "n,rank,single_dense_bytes,dual_dense_bytes,shared_trial_dense_bytes,"
           "free_before_warmup_bytes,free_after_single_bytes,free_after_both_bytes,"
           "single_increment_bytes,dual_increment_bytes,both_retained_bytes\n";
    for (int rank : {0, 1}) {
        const auto full = dense_bytes(problem.n, 1, rank);
        const auto split = dense_bytes(problem.n, 2, rank);
        out << problem.n << ',' << rank << ',' << full << ',' << split << ','
            << std::max(full, split) << ',' << before[rank] << ',' << after_single[rank] << ','
            << after_both[rank] << ',' << before[rank] - after_single[rank] << ','
            << after_single[rank] - after_both[rank] << ',' << before[rank] - after_both[rank] << '\n';
    }
    out.close();
}

void run(const Problem& problem, int repetitions) {
    const int n = problem.n;
    Card cards[] = {{0, n}, {1, n}};
    Matrix single(problem.a.size()), dual(problem.a.size());
    std::ofstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.open("timing.csv");
    out << "n,rep,position,gpus,panel,upload_ms,product_ms,gather_ms,total_ms,exact_dots,"
           "compared_entries,upload_bytes,return_bytes\n" << std::fixed << std::setprecision(6);
    warm_up(problem, cards, single, dual);
    for (int rep = 0; rep < repetitions; ++rep) {
        const int first = rep % 2 ? 2 : 1;
        Timing pair[2];
        for (int devices : {first, 3 - first})
            pair[devices - 1] = measure(problem, cards, devices, devices == 1 ? single : dual);
        problem.compare(single, dual);
        for (int devices : {first, 3 - first}) {
            const auto& t = pair[devices - 1];
            const auto bytes = single.size() * sizeof(double);
            out << n << ',' << rep << ',' << (devices == first ? 1 : 2) << ',' << devices << ','
                << panel << ',' << t.upload << ',' << t.product << ',' << t.gather << ',' << t.total
                << ',' << problem.witnesses.size() << ',' << single.size() << ','
                << bytes * (1 + devices) << ',' << bytes << '\n';
        }
        out.flush();
        std::cerr << "verified " << n << " pair " << rep + 1 << '/' << repetitions << '\n';
    }
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 2 && argc != 5) throw std::invalid_argument("study n [seed repetitions sha256]");
        const int n = std::stoi(argv[1]);
        if (n != 65 && n != 16384 && n != 32768)
            throw std::invalid_argument("supported orders: 65, 16384, 32768");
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
