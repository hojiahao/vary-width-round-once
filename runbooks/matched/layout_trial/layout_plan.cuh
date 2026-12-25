// Included in ozbench::detail with OZAKI_ENABLE_HISTOGRAM_SELECTOR.
// Short products pay for output processing on every rectangle. Approximate
// that cost by the signed bound's bit length, with a one-wave floor per
// launch. A100 has 108 SMs. 16 is the planner's existing output tile size.
inline Method layout_plan(const std::vector<int>& left, const std::vector<int>& right,
                          int k, Partition& rows, Partition& cols) {
    rows = histogram_groups(left, 32);
    cols = histogram_groups(right, 32);
    Method chosen = Method::global;
    if (rows.groups.size() > 1 || cols.groups.size() > 1) {
        int guard = 1;
        for (int t = k-1; t; t >>= 1) ++guard;
        const auto cost = [guard](int m, int n, int a, int b) {
            if (!a || !b) return 0.0;
            const double tiles = double(m/16) * (n/16);
            return std::max(tiles, 108.0) * (a + b + guard);
        };
        const double uniform = cost(padded(int(left.size()), 16), padded(int(right.size()), 16),
                                    rows.groups.back().width, cols.groups.back().width);
        double grouped = 0;
        for (const auto& r : rows.groups)
            for (const auto& c : cols.groups)
                grouped += cost(r.pad, c.pad, r.width, c.width);
        if (grouped < 0.94 * uniform) chosen = Method::group32;
    }
    fill_histogram_ids(rows, left, chosen);
    fill_histogram_ids(cols, right, chosen);
    return chosen;
}
