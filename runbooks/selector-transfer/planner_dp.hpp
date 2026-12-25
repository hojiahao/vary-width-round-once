#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

// Host only. The channel oracle belongs to the arithmetic backend. It must
// return 0 for a zero operand, a positive prefix length, or -1 for wide.
namespace ozadaptive {

struct Bin {
    int width;
    int count;
};
using Axis = std::vector<Bin>;
struct Plan {
    Axis rows, cols;
    int bin;  // 0 = uniform, 8/32 = fixed, 1 = nonuniform cuts
    double ms;
};

struct Selection {
    Plan plan;
    // Zero denotes a bounded fallback to the original alternating search.
    std::size_t partitions;
};

inline int pad16(int x) {
    if (x < 1 || x > std::numeric_limits<int>::max() - 15)
        throw std::range_error("invalid padded dimension");
    return ((x + 15) / 16) * 16;
}

inline Axis histogram(const std::vector<int>& widths) {
    if (widths.empty() || widths.size() > std::numeric_limits<int>::max() - 15)
        throw std::range_error("invalid number of binary64 widths");
    const auto max_width = *std::max_element(widths.begin(), widths.end());
    if (max_width < 0 || max_width > 2098) throw std::range_error("invalid binary64 width");
    std::vector<int> counts(max_width + 1);
    for (int w : widths) {
        if (w < 0) throw std::range_error("negative binary64 width");
        ++counts[w];
    }
    Axis result;
    for (int w = 0; w <= max_width; ++w)
        if (counts[w]) result.push_back({w, counts[w]});
    return result;
}

inline Axis coarsen(const Axis& bins, int step) {
    Axis result;
    for (auto b : bins) {
        if (result.empty() || (step && (b.width + step - 1) / step !=
                                    (result.back().width + step - 1) / step)) {
            result.push_back(b);
        } else {
            result.back().width = b.width;
            result.back().count += b.count;
        }
    }
    return result;
}

// Preserve original order inside every selected interval. Verify the
// histogram counts before the device uses any of the indirect indices.
inline std::vector<int> ordered_ids(const std::vector<int>& widths, const Axis& groups) {
    std::vector<int> ids(widths.size()), cursor, ends;
    int offset = 0;
    for (auto bin : groups) {
        cursor.push_back(offset);
        offset += bin.count;
        ends.push_back(offset);
    }
    if (offset != static_cast<int>(widths.size()))
        throw std::logic_error("incomplete width partition");
    for (int i = 0; i < offset; ++i) {
        const auto it = std::lower_bound(groups.begin(), groups.end(), widths[i],
                                         [](Bin b, int w) { return b.width < w; });
        const auto j = it - groups.begin();
        if (it == groups.end() || cursor[j] >= ends[j])
            throw std::logic_error("inconsistent width histogram");
        ids[cursor[j]++] = i;
    }
    return ids;
}

// Count all launch terms once per physical call. With a merged wide
// kernel the existence of ANY wide output depends only on the two maxima.
template<class Model, class Channels>
class Planner {
    const Model& model;
    Channels channels;
    int k, pk;
    std::vector<int> garner;
    bool merged;
    double pack(int padded, int q) const {
        return q ? model.pack[0] + model.pack[1] * (double(padded) * pk * q / 1e6) : 0;
    }
    double wide_launch() const { return model.wide[0] + model.wide[2] * (k / 1e3); }

    // For a chosen upper width the stage features are affine in group
    // count and padded count. prefix[j] charges the first j partner packs
    // at their current q. active is the length of the non-wide prefix.
    struct Edge {
        double base = 0, per_row = 0, per_pad = 0;
        std::vector<double> prefix{0.0};
        std::size_t active() const { return prefix.size() - 1; }
    };

    Edge edge(int width, const Axis& fixed) const {
        Edge e;
        int peak = 0;
        for (auto partner : fixed) {
            const int q = channels(width, partner.width);
            if (q < 0) {
                if (!merged) e.base += wide_launch();
                e.per_row += model.wide[1] * (double(partner.count) * k / 1e9);
                continue;
            }
            const double padded = pad16(partner.count);
            e.prefix.push_back(e.prefix.back() + pack(int(padded), q));
            if (q) {
                peak = std::max(peak, q);
                e.base += model.gemm[0] + model.gemm[2] * (q * padded * pk / 1e6);
                e.per_pad += model.gemm[1] * (padded * pk * q / 1e9)
                           + model.gemm[2] * (q * (pk + 4 * padded) / 1e6);
            }
            e.base += model.recover[0];
            e.per_row += (model.recover[1] * garner.at(q) + model.recover[2]) * partner.count / 1e6;
        }
        if (peak) {
            e.base += model.pack[0];
            e.per_pad += model.pack[1] * (double(pk) * peak / 1e6);
        }
        return e;
    }

public:
    Planner(const Model& fitted, Channels oracle, int inner, const std::vector<int>& limb_work,
            bool merge_wide = false)
        : model(fitted), channels(oracle), k(inner), garner(limb_work), merged(merge_wide) {
        if (k <= 0 || k > std::numeric_limits<int>::max() - 31)
            throw std::range_error("invalid inner dimension");
        pk = (k + 31) / 32 * 32;
    }

    // Independent full-plan scoring, also used to retain the cheaper fixed
    // control on ties. No packing multiplication by number of partners.
    double score(const Axis& rows, const Axis& cols) const {
        std::vector<int> col_q(cols.size());
        std::uint64_t wide_outputs = 0;
        double ms = 0;
        for (auto r : rows) {
            int row_q = 0;
            for (std::size_t j = 0; j < cols.size(); ++j) {
                auto c = cols[j];
                const int q = channels(r.width, c.width);
                if (q < 0) {
                    if (!merged || !wide_outputs) ms += wide_launch();
                    wide_outputs += std::uint64_t(r.count) * c.count;
                    continue;
                }
                if (q) {
                    const double pm = pad16(r.count), pn = pad16(c.count);
                    ms += model.gemm[0] + model.gemm[1] * (pm * pn * pk * q / 1e9)
                        + model.gemm[2] * (q * ((pm + pn) * pk + 4 * pm * pn) / 1e6);
                }
                const double outputs = double(r.count) * c.count;
                ms += model.recover[0] + outputs / 1e6 * (model.recover[1] * garner.at(q) + model.recover[2]);
                row_q = std::max(row_q, q);
                col_q[j] = std::max(col_q[j], q);
            }
            ms += pack(pad16(r.count), row_q);
        }
        for (std::size_t j = 0; j < cols.size(); ++j) ms += pack(pad16(cols[j].count), col_q[j]);
        // Charge identical wide work once so splitting a merged call cannot
        // win a tie through rounding many small floating-point terms.
        ms += model.wide[1] * (double(wide_outputs) * k / 1e9);
        if (!std::isfinite(ms)) throw std::overflow_error("nonfinite calibrated plan cost");
        return ms;
    }

    // Exact optimum over all contiguous cuts of sorted widths on one axis.
    // q is nondecreasing until it turns wide. Charge a partner's maximum q
    // exactly once, when the next selected endpoint goes wide for it.
    // Packs still active at the final endpoint are constant across all cuts.
    Axis optimize(const Axis& bins, const Axis& fixed) const {
        if (bins.empty() || fixed.empty()) throw std::invalid_argument("empty axis");
        const std::size_t n = bins.size();
        std::vector<int> count(n + 1);
        std::vector<std::size_t> prev(n + 1);
        std::vector<double> best(n + 1);
        std::vector<Edge> edges;
        edges.reserve(n);
        for (std::size_t end = 1; end <= n; ++end) {
            const auto b = bins[end - 1];
            count[end] = count[end - 1] + b.count;
            edges.push_back(edge(b.width, fixed));
            const auto& curr = edges.back();
            best[end] = std::numeric_limits<double>::infinity();
            for (std::size_t i = 0; i < end; ++i) {
                const int size = count[end] - count[i];
                double cost = best[i] + curr.base + curr.per_row * size + curr.per_pad * pad16(size);
                if (i) {
                    const auto& prefix = edges[i - 1].prefix;
                    cost += prefix.back() - prefix.at(curr.active());
                }
                if (cost < best[end]) {
                    best[end] = cost;
                    prev[end] = i;
                }
            }
            if (!std::isfinite(best[end])) throw std::overflow_error("invalid axis cost");
        }
        Axis result;
        for (auto end = n; end; end = prev[end])
            result.push_back({bins[end - 1].width, count[end] - count[prev[end]]});
        std::reverse(result.begin(), result.end());
        return result;
    }

    Plan choose(const Axis& rows, const Axis& cols) const {
        if (rows.empty() || cols.empty()) throw std::invalid_argument("empty axis");
        Plan best{coarsen(rows, 0), coarsen(cols, 0), 0, 0};
        best.ms = score(best.rows, best.cols);
        // Widths are sorted. If even the narrowest pair is wide, no cut
        // can reduce wide work or improve on a single launch.
        if (channels(rows.front().width, cols.front().width) < 0) return best;
        for (int step : {32, 8}) {
            auto r = coarsen(rows, step), c = coarsen(cols, step);
            const double ms = score(r, c);
            if (ms < best.ms) best = {std::move(r), std::move(c), step, ms};
        }
        // One sweep in each direction from the same timed winner. The
        // selection across both axes is a heuristic, not a joint optimum.
        const Plan seed = best;
        for (bool first_rows : {true, false}) {
            Axis r, c;
            if (first_rows) {
                r = optimize(rows, seed.cols);
                c = optimize(cols, r);
            } else {
                c = optimize(cols, seed.rows);
                r = optimize(rows, c);
            }
            const double ms = score(r, c);
            if (ms < best.ms) best = {std::move(r), std::move(c), 1, ms};
        }
        return best;
    }

    // Enumerate one representative of every possible short-axis partition.
    // For each representative, optimize() minimizes over the other axis.
    // Exactness concerns the fitted stage cost, not elapsed device time.
    Selection choose_joint(const Axis& rows, const Axis& cols,
                           std::size_t max_partitions = 32) const {
        if (rows.empty() || cols.empty()) throw std::invalid_argument("empty axis");
        const bool fix_rows = rows.size() <= cols.size();
        const Axis& small = fix_rows ? rows : cols;
        const Axis& large = fix_rows ? cols : rows;
        const auto cuts = small.size() - 1;
        if (cuts >= std::numeric_limits<std::size_t>::digits ||
            (std::size_t{1} << cuts) > max_partitions)
            return {choose(rows, cols), 0};

        const auto count = std::size_t{1} << cuts;
        auto best = choose(rows, cols);
        for (std::size_t mask = 0; mask < count; ++mask) {
            Axis fixed;
            int total = 0;
            for (std::size_t i = 0; i < small.size(); ++i) {
                total += small[i].count;
                if (i == cuts || (mask >> i & 1)) {
                    fixed.push_back({small[i].width, total});
                    total = 0;
                }
            }
            auto other = optimize(large, fixed);
            auto& r = fix_rows ? fixed : other;
            auto& c = fix_rows ? other : fixed;
            const double ms = score(r, c);
            if (ms < best.ms) best = {std::move(r), std::move(c), 1, ms};
        }
        return {std::move(best), count};
    }
};

} // namespace ozadaptive
