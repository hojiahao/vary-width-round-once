#include "problem.hpp"
#include "exact.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <set>
#include <stdexcept>

namespace {
// Reproduce benchmarks/generate_rect.cpp plain inputs in contiguous memory.
// Hash its complete binary format, including the integer-dot witnesses, without
// materializing a second 16 GiB copy on disk.
void check_digest(const Problem& problem, const std::string& expected) {
    const auto n = static_cast<std::uint32_t>(problem.n);
    const std::uint32_t header[] = {n, n, n, static_cast<std::uint32_t>(problem.witnesses.size())};
    static_assert(sizeof(Problem::Witness) == 16);
    FILE* stream = popen("sha256sum > input.sha256", "w");
    if (!stream) throw std::runtime_error("cannot start sha256sum");
    const bool written = fwrite(header, sizeof(header), 1, stream) == 1 &&
        fwrite(problem.a.data(), sizeof(double), problem.a.size(), stream) == problem.a.size() &&
        fwrite(problem.bt.data(), sizeof(double), problem.bt.size(), stream) == problem.bt.size() &&
        fwrite(problem.witnesses.data(), sizeof(Problem::Witness), problem.witnesses.size(), stream)
            == problem.witnesses.size();
    const int status = pclose(stream);
    std::string digest;
    if (!written || status || !(std::ifstream("input.sha256") >> digest) || digest != expected)
        throw std::runtime_error("generated case differs from archived generate_rect bytes");
}

Matrix row(const Matrix& values, std::size_t index, int n) {
    const auto first = values.begin() + index * n;
    return Matrix(first, first + n);
}
}  // namespace

Problem::Problem(int order, unsigned seed, const std::string& expected)
    : n(order), a(std::size_t(n) * n), bt(a.size()) {
    // A and B^T use independent random streams. Preserve their element order.
    for (auto* operand : {&a, &bt}) {
        std::mt19937_64 rng(seed ^ (operand == &bt ? 0xd585836401722a69ULL : 0x2e5aa1fc234f560bULL));
        std::normal_distribution<double> normal;
        for (double& x : *operand) x = normal(rng);
    }
    std::mt19937_64 rng(seed ^ 0xc5aefa2f969bfc0bULL);
    std::uniform_int_distribution<std::uint64_t> draw(0, a.size() - 1);
    std::set<std::uint64_t> indices;
    while (indices.size() < 1024) indices.insert(draw(rng));
    for (const auto index : indices) {
        const auto dot = exact::dot(row(a, index / n, n), row(bt, index % n, n));
        witnesses.push_back({index, exact::bits(dot)});
    }
    check_digest(*this, expected);
}

void Problem::check(const Matrix& result) const {
    for (const auto& w : witnesses) {
        if (exact::bits(result.at(w.index)) != w.bits)
            throw std::runtime_error("exact dot mismatch at index " + std::to_string(w.index));
    }
}

void Problem::compare(const Matrix& single, const Matrix& dual) const {
    if (single.size() != a.size() || dual.size() != a.size())
        throw std::runtime_error("output extent mismatch");
    check(single);
    check(dual);
    if (std::memcmp(single.data(), dual.data(), single.size() * sizeof(double))) {
        auto mismatch = std::mismatch(single.begin(), single.end(), dual.begin(),
            [](double x, double y) { return exact::bits(x) == exact::bits(y); });
        throw std::runtime_error("paired output mismatch at index " +
                                 std::to_string(mismatch.first - single.begin()));
    }
}

#ifdef OZAKI_TEST_STRIPES
int main(int argc, char** argv) {
    if (argc != 2) return 1;
    const Problem p(65, 826310, argv[1]);
    Matrix single(p.a.size()), dual(p.a.size());
    for (int devices : {1, 2}) {
        Matrix& out = devices == 1 ? single : dual;
        for (int rank = 0; rank < devices; ++rank) {
            const auto part = stripe(p.n, devices, rank);
            for (int i = part.first; i < part.first + part.rows; ++i) {
                for (int j = 0; j < p.n; ++j) {
                    out[i * p.n + j] = exact::dot(row(p.a, i, p.n), row(p.bt, j, p.n));
                }
            }
        }
    }
    p.compare(single, dual);
    for (int n : {65, 16384, 32768}) {
        const auto x = stripe(n, 2, 0), y = stripe(n, 2, 1);
        if (x.first || x.rows != y.first || y.first + y.rows != n)
            throw std::runtime_error("invalid row assignment");
    }
    // A perturbation away from the sampled dots must still fail whole-output validation.
    std::size_t index = 0;
    for (const auto& w : p.witnesses)
        if (w.index == index) ++index;
    dual[index] = exact::from_bits(exact::bits(dual[index]) ^ 1);
    p.check(dual);
    try {
        p.compare(single, dual);
    } catch (const std::runtime_error&) {
        std::cout << "CPU only: archived input format, 1024 witnesses, 4225 entries, "
                     "16K/32K row coverage and off-sample bit error detection passed\n";
        return 0;
    }
    return 1;
}
#endif
