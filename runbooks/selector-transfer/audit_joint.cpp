// Offline lost-opportunity audit for the fitted, unpaneled, merged-wide model.
// All times are model costs. No measurements are used to select cuts.
#include "residue.hpp"
#include "planner_dp.hpp"
#include <array>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>

namespace {
#include "planner_time.cuh"

using namespace ozadaptive;

struct Capture {
    int m = 0, n = 0, k = 0;
    Axis rows, cols;
};

std::map<std::string, Capture> read_captures(std::istream& in) {
    std::string line;
    std::map<std::string, Capture> cases;
    if (!std::getline(in,line) || line != "case,m,n,k,axis,width,count")
        throw std::invalid_argument("expected capture_widths.csv header");
    while (std::getline(in,line)) {
        std::replace(line.begin(), line.end(), ',', ' ');
        std::istringstream fields(line);
        std::string name, extra;
        int m, n, k, width, count;
        char side;
        if (!(fields >> name >> m >> n >> k >> side >> width >> count) || (fields >> extra) ||
            (side != 'A' && side != 'B') || m <= 0 || n <= 0 || k <= 0 ||
            m > 1000000 || n > 1000000 || k > 1000000 ||
            1LL*m*n > 4LL*std::numeric_limits<int>::max() || width < 0 || width > 2098 || count < 1)
            throw std::invalid_argument("invalid width record");
        auto [it, added] = cases.try_emplace(name, Capture{m,n,k,{},{}});
        Capture& data = it->second;
        if (!added && (m != data.m || n != data.n || k != data.k))
            throw std::invalid_argument("dimensions changed for " + name);
        auto& bins = side == 'A' ? data.rows : data.cols;
        if (!bins.empty() && width <= bins.back().width)
            throw std::invalid_argument("unsorted or duplicate widths for " + name);
        bins.push_back({width, count});
    }
    if (!in.eof() || cases.empty()) throw std::invalid_argument("missing histogram records");
    return cases;
}

long long population(const Axis& bins) {
    long long size = 0;
    for (auto b : bins) size += b.count;
    return size;
}

struct Bounds {
    double lower, upper;
    int leaves = 0;
    bool complete = true;
};

// A single short-axis interval may use a private partner partition in
// this relaxation. Charge only its share of each partner pack. On any
// common partition, each local prefix is bounded by the actual peak
// prefix and the population shares sum to one. Keep the interval's own
// pack at its full peak cost, including when its last partner is wide.
template<class Oracle>
Bounds audit(const StageCosts& model, const Oracle& q, int k, const std::vector<int>& work,
             const Axis& bins, const Axis& partners, double incumbent) {
    if (q(bins.front().width, partners.front().width) < 0)
        return {incumbent, incumbent}; // Every pair is wide, one merged launch.
    const Planner full(model,q,k,work,true);
    const int size = static_cast<int>(bins.size());
    const double total = population(bins);
    const int largest = partners.back().width;
    const double launch = q(bins.back().width,largest) < 0 ?
        model.wide[0] + model.wide[2] * (k / 1e3) : 0;
    struct Edge {
        int start;
        Bin group;
        double cost;
    };
    std::vector<std::vector<Edge>> edges(size+1);
    std::vector<double> lower(size+1, 0);
    lower[0] = launch;
    for (int j = 1; j <= size; ++j) {
        const int width = bins[j-1].width;
        // If even the narrowest partner is wide, every later interval
        // also goes wide. Combining this suffix leaves its cost unchanged.
        if (j < size && q(width,partners.front().width) < 0) {
            lower[j] = std::numeric_limits<double>::infinity();
            continue;
        }
        int count = 0;
        for (int i = j-1; i >= 0; --i) {
            count += bins[i].count;
            const double share = count / total;
            StageCosts relaxed = model;
            relaxed.wide[0] = relaxed.wide[2] = 0;
            // With just one fixed group, each packed partner participates
            // in exactly one GEMM. Deduct its uncharged pack fraction
            // using the launch and padded-product coefficients. Dividing
            // by padded rows converts M'N'K'q/1e9 to N'K'q/1e6.
            relaxed.gemm[0] -= (1-share) * model.pack[0];
            relaxed.gemm[1] -= (1-share) * model.pack[1] * 1000. / pad16(count);
            const Planner local(relaxed,q,k,work,true);
            const Axis fixed{{width,count}};
            const auto cuts = local.optimize(partners,fixed);
            const double cost = local.score(fixed,cuts);
            edges[j].push_back({i, fixed.front(), cost});
        }
        auto key = [&](const Edge& edge) { return lower[edge.start] + edge.cost; };
        std::sort(edges[j].begin(),edges[j].end(),
                  [&](const Edge& x,const Edge& y) {
                      return key(x) == key(y) ? x.start < y.start : key(x) < key(y);
                  });
        lower[j] = key(edges[j].front());
    }

    // Traverse cut sequences backwards. A prefix with this relaxed minimum
    // can only get more expensive when all groups must share partner cuts.
    const double slack = 1e-10 * std::max(1.,incumbent);
    if (lower.back() > incumbent + slack) throw std::logic_error("inconsistent lower bound");
    Bounds result{std::min(lower.back(),incumbent),incumbent};
    if (incumbent - result.lower <= slack) return result;
    Axis suffix;
    auto visit = [&](auto&& self, int j, double cost) -> void {
        if (!j) {
            if (result.leaves == 8192) {
                result.complete = false;
                return;
            }
            ++result.leaves;
            Axis fixed(suffix.rbegin(),suffix.rend());
            const auto cuts = full.optimize(partners,fixed);
            const double exact = full.score(fixed,cuts);
            if (cost + launch > exact + slack) throw std::logic_error("invalid path bound");
            result.upper = std::min(result.upper,exact);
            return;
        }
        for (const auto& edge : edges[j]) {
            const double next = cost + edge.cost;
            if (!result.complete || lower[edge.start] + next > result.upper + slack) break;
            suffix.push_back(edge.group);
            self(self,edge.start,next);
            suffix.pop_back();
        }
    };
    visit(visit,size,0);
    if (result.complete) result.lower = result.upper;
    return result;
}

void replay(const std::string& name, const Capture& c, const StageCosts& model, bool crosscheck) {
    if (population(c.rows) != c.m || population(c.cols) != c.n)
        throw std::invalid_argument("incomplete width histogram for " + name);
    std::vector<int> work{0};
    int prev = 1;
    for (const auto& product : residue::moduli().product) {
        int current = boost::multiprecision::msb(product)/32 + 1;
        if (product != 1) work.push_back(work.back() + 1 + prev + current);
        prev = current;
    }
    const int top = std::max(c.rows.back().width,c.cols.back().width);
    std::vector<int> cache((top+1)*(top+1), -2);
    const auto q = [&](int a, int b) {
        if (!a || !b) return 0;
        if (1LL*c.k*125*125 > std::numeric_limits<int>::max()) return -1;
        auto& value = cache[a*(top+1)+b];
        if (value == -2) value = residue::channels(a,b,c.k);
        return value;
    };
    const Planner planner(model,q,c.k,work,true);
    const auto fixed = [&](int step) {
        return planner.score(coarsen(c.rows,step),coarsen(c.cols,step));
    };
    const auto sweeps = planner.choose(c.rows,c.cols);
    const auto online = planner.choose_joint(c.rows,c.cols);
    const bool shorter_rows = c.rows.size() <= c.cols.size();
    const auto& bins = shorter_rows ? c.rows : c.cols;
    const auto& partners = shorter_rows ? c.cols : c.rows;
    const auto bounds = audit(model,q,c.k,work,bins,partners,online.plan.ms);
    std::size_t checked = 0;
    if (crosscheck && bins.size() <= 17) {
        const auto reference = planner.choose_joint(c.rows,c.cols,65536);
        const double slack = 1e-10 * std::max(1.,online.plan.ms);
        if (bounds.lower > reference.plan.ms + slack || bounds.upper < reference.plan.ms - slack)
            throw std::logic_error("brute-force comparison failed for " + name);
        checked = reference.partitions;
    }
    std::cout << name << ',' << c.m << ',' << c.n << ',' << c.k << ','
              << c.rows.size() << ',' << c.cols.size() << ',' << online.partitions << ','
              << fixed(0) << ',' << fixed(32) << ',' << fixed(8) << ',' << sweeps.ms << ','
              << online.plan.ms << ',' << online.plan.bin << ',' << bounds.lower << ','
              << bounds.upper << ',' << bounds.complete << ',' << bounds.leaves << ',' << checked << '\n';
}
} // namespace

int main(int argc, char** argv) try {
    if (argc > 2 || (argc == 2 && std::string(argv[1]) != "--crosscheck"))
        throw std::invalid_argument("usage: audit_joint [--crosscheck] < widths.csv");
    const auto model = StageCosts::load();
    const auto cases = read_captures(std::cin);
    std::cout << "case,m,n,k,row_widths,col_widths,online_partitions,uniform_ms,bin32_ms,bin8_ms,"
                 "sweeps_ms,online_ms,plan,lower_ms,upper_ms,resolved,leaves,crosscheck_partitions\n"
              << std::setprecision(16);
    for (const auto& entry : cases) replay(entry.first,entry.second,model,argc == 2);
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
