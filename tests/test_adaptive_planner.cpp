// CPU-only exhaustive reference and replay. Uses the same calibrated model,
// channel products, padding and INT32 guard as the CUDA full-rectangle path.
#include "residue.hpp"
#include "planner_dp.hpp"
#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <string>

namespace {
#include "planner_time.cuh"

using namespace ozadaptive;

struct Basis {
    std::vector<int> used;
    std::vector<int> garner{0};
    Basis() {
        for (const auto& p : residue::moduli().product) {
            used.push_back(boost::multiprecision::msb(p) / 32 + 1);
            if (used.size() > 1)
                garner.push_back(garner.back() + 1 + used.back() + used[used.size() - 2]);
        }
    }
};

struct Channels {
    int k;
    mutable std::map<std::pair<int, int>, int> cache;
    int operator()(int a, int b) const {
        if (!a || !b) return 0;
        if (1LL * k * 125 * 125 > std::numeric_limits<int>::max()) return -1;
        auto [it, fresh] = cache.emplace(std::minmax(a, b), 0);
        if (fresh) it->second = residue::channels(a, b, k);
        return it->second;
    }
};

int get_channels(int a, int b, int, Channels& oracle, const Basis&) {
    return oracle(a, b);
}

struct Physical {
    struct Group { int width, count, pad; };
    std::vector<Group> groups;
    explicit Physical(const Axis& bins) {
        for (auto b : bins) groups.push_back({b.width, b.count, pad16(b.count)});
    }
};

Axis masked(const Axis& bins, unsigned mask) {
    Axis result;
    int count = 0;
    for (unsigned i = 0; i < bins.size(); ++i) {
        count += bins[i].count;
        if (i + 1 == bins.size() || (mask & (1u << i))) {
            result.push_back({bins[i].width, count});
            count = 0;
        }
    }
    return result;
}

void close(double actual, double expected) {
    if (std::abs(actual - expected) > 1e-11 * std::max(1.0, std::abs(expected)))
        throw std::logic_error("cost mismatch: " + std::to_string(actual) + " vs " + std::to_string(expected));
}

void check_groups(const Axis& bins, const std::vector<int>& widths) {
    const auto ids = ordered_ids(widths, bins);
    std::size_t first = 0;
    for (auto b : bins) {
        int maximum = 0;
        for (int i = 0; i < b.count; ++i) {
            if (i && ids[first+i] <= ids[first+i-1])
                throw std::logic_error("unstable index order");
            maximum = std::max(maximum, widths.at(ids[first+i]));
        }
        if (maximum != b.width) throw std::logic_error("group maximum changed");
        first += b.count;
    }
}

std::uint64_t wide_outputs(const Axis& rows, const Axis& cols, int k) {
    Channels q{k, {}};
    std::uint64_t outputs = 0;
    for (auto a : rows)
        for (auto b : cols)
            if (q(a.width,b.width) < 0) outputs += std::uint64_t(a.count) * b.count;
    return outputs;
}

void all_wide_tie(const Basis& basis) {
    // Seven bins exceed the default joint budget. Summing the 49 separate
    // group8 charges used to make them slightly cheaper than one wide call.
    const Axis bins{{257,3}, {265,3}, {273,3}, {281,3}, {289,3}, {297,3}, {305,3}};
    constexpr int k = 1000;
    StageCosts model{};
    model.wide = {0.02, 1.0, 0.0};
    Channels q{k, {}};
    int queries = 0;
    auto oracle = [&](int a, int b) {
        ++queries;
        return q(a, b);
    };
    Planner planner(model, oracle, k, basis.garner, true);
    const auto chosen = planner.choose_joint(bins, bins);
    if (chosen.plan.bin != 0 || queries > 2)
        throw std::logic_error("all-wide search should stop at the uniform plan");
    for (int step : {32, 8}) {
        const auto grouped = coarsen(bins, step);
        if (planner.score(grouped, grouped) != chosen.plan.ms)
            throw std::logic_error("merged wide cost depends on partition");
    }
    if (planner.choose_joint(bins, bins, 64).plan.bin != 0)
        throw std::logic_error("joint enumeration broke an all-wide tie");
}

void exhaustive(const StageCosts& model, const Basis& basis) {
    std::mt19937 rng(20261225);
    int trials = 0, comparisons = 0, mixed = 0, joint_improvements = 0, pairs = 0;
    for (int k : {1, 256, 257, 8192, 137438, 137439}) {
        for (int t = 0; t < 64; ++t) {
            auto axis = [&](int size) {
                std::vector<int> widths;
                for (int i = 0; i < size; ++i) {
                    int width = rng() % 349;
                    if (!i && t % 2) width = 0;
                    if (i + 1 == size && t % 3 == 1) width = 2098;
                    widths.insert(widths.end(), 1 + rng() % 191, width);
                }
                return histogram(widths);
            };
            auto rows = axis(1 + rng() % 9);
            auto cols = axis(1 + rng() % 6);
            Channels q{k, {}};
            for (bool merged : {false, true}) {
                Planner modelled(model, q, k, basis.garner, merged);
                double best = std::numeric_limits<double>::infinity();
                double optimum = best;
                for (unsigned mask = 0; mask < (1u << (rows.size()-1)); ++mask) {
                    auto r = masked(rows, mask);
                    double cost = calibrated_cost(Physical(r), Physical(cols), k, (k+31)/32*32, q, basis);
                    int wide = 0;
                    for (auto a : r)
                        for (auto b : cols) wide += q(a.width,b.width) < 0;
                    if (merged && wide > 1)
                        cost -= (wide - 1) * (model.wide[0] + model.wide[2] * (k / 1e3));
                    close(modelled.score(r, cols), cost);
                    best = std::min(best, cost);
                    ++comparisons;
                    for (unsigned j = 0; j < (1u << (cols.size()-1)); ++j) {
                        optimum = std::min(optimum, modelled.score(r, masked(cols, j)));
                        ++pairs;
                    }
                }
                auto chosen = modelled.optimize(rows, cols);
                close(modelled.score(chosen, cols), best);
                auto plan = modelled.choose(rows, cols);
                for (int step : {0, 8, 32})
                    if (plan.ms > modelled.score(coarsen(rows,step), coarsen(cols,step)))
                        throw std::logic_error("fixed control omitted");
                const auto joint = modelled.choose_joint(rows, cols);
                close(joint.plan.ms, optimum);
                const auto expected = 1u << (std::min(rows.size(),cols.size()) - 1);
                if (joint.partitions != expected) throw std::logic_error("missing partition");
                const auto fallback = modelled.choose_joint(rows, cols, expected - 1);
                if (fallback.partitions) throw std::logic_error("exceeded partition budget");
                close(fallback.plan.ms, plan.ms);
                joint_improvements += joint.plan.ms + 1e-11 < plan.ms;
                mixed += plan.bin == 1;
                ++trials;
            }
        }
    }
    if (!mixed) throw std::logic_error("nonuniform candidate never selected");
    std::cerr << "axis_optima=" << trials << " enumerated_partitions=" << comparisons
              << " partition_pairs=" << pairs << " joint_improvements=" << joint_improvements
              << " nonuniform_chosen=" << mixed << '\n';
}

std::vector<int> read_widths(std::ifstream& in, int n, int k) {
    std::vector<int> widths(n);
    std::vector<double> line(k);
    for (int& width : widths) {
        in.read(reinterpret_cast<char*>(line.data()), k * sizeof(double));
        width = residue::width(line.data(), k);
    }
    return widths;
}

void replay(const StageCosts& model, const Basis& basis, const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    in.exceptions(std::ios::badbit | std::ios::failbit);
    std::array<std::uint32_t,4> shape;
    in.read(reinterpret_cast<char*>(shape.data()), sizeof(shape));
    const auto [m,n,k,checks] = shape;
    if (!m || !n || !k || m > 1000000 || n > 1000000 || k > 1000000 ||
        std::filesystem::file_size(path) != 16 + (m + n) * 8ULL * k + 16ULL * checks)
        throw std::invalid_argument("expected a frozen rectangular capture");
    const auto left = read_widths(in,m,k), right = read_widths(in,n,k);
    const auto rows = histogram(left), cols = histogram(right);
    Planner plan(model, Channels{int(k), {}}, k, basis.garner);
    const double global = plan.score(coarsen(rows,0), coarsen(cols,0));
    const double b32 = plan.score(coarsen(rows,32), coarsen(cols,32));
    const double b8 = plan.score(coarsen(rows,8), coarsen(cols,8));
    const auto adaptive = plan.choose(rows,cols);
    check_groups(adaptive.rows, left);
    check_groups(adaptive.cols, right);
    const int fixed = global <= std::min(b32,b8) ? 0 : (b32 <= b8 ? 32 : 8);
    const auto fixed_rows = coarsen(rows, fixed), fixed_cols = coarsen(cols, fixed);
    std::cout << path.stem().string() << ',' << m << ',' << n << ',' << k << ','
              << rows.size() << ',' << cols.size() << ',' << global << ',' << b32 << ',' << b8 << ','
              << std::min({global, b32, b8}) << ',' << adaptive.ms << ',' << adaptive.bin << ','
              << adaptive.rows.size() << ',' << adaptive.cols.size() << ','
              << fixed_rows.size() * fixed_cols.size() << ','
              << wide_outputs(fixed_rows,fixed_cols,k) << ','
              << wide_outputs(adaptive.rows,adaptive.cols,k) << '\n';
}
} // namespace

int main(int argc, char** argv) try {
    const auto model = StageCosts::load();
    const Basis basis;
    all_wide_tie(basis);
    exhaustive(model,basis);
    if (argc > 1) {
        std::cout << "case,m,n,k,row_widths,col_widths,uniform_model_ms,bin32_model_ms,bin8_model_ms,"
                     "fixed_model_ms,adaptive_model_ms,plan,row_groups,col_groups,fixed_rectangles,"
                     "fixed_wide_outputs,adaptive_wide_outputs\n" << std::setprecision(12);
        for (int i = 1; i < argc; ++i) replay(model,basis,argv[i]);
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
