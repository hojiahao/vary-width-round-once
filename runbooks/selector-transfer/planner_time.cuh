// Included in ozbench::detail after the physical-plan data structures.
struct StageCosts {
    std::array<double, 2> pack;
    std::array<double, 3> gemm, recover, wide;

    static StageCosts load() {
        const char* file = std::getenv("OZAKI_TIME_MODEL");
        if (!file) throw std::runtime_error("set OZAKI_TIME_MODEL for calibrated selection");
        std::ifstream input(file);
        std::string signature, extra;
        if (!(input >> signature) || signature != "OZAKI_STAGE_MS_V1")
            throw std::runtime_error("invalid timing model header");
        StageCosts model{};
        auto read = [&input](auto& coefficients) {
            for (auto& v : coefficients)
                if (!(input >> v) || !std::isfinite(v) || v < 0)
                    throw std::runtime_error("invalid timing coefficient");
        };
        read(model.pack);
        read(model.gemm);
        read(model.recover);
        read(model.wide);
        if (input >> extra) throw std::runtime_error("unexpected trailing timing coefficients");
        return model;
    }
};

template<class Partition, class ConfigCache, class Tables>
inline double calibrated_cost(const Partition& rows, const Partition& cols,
                              int k, int kpad, ConfigCache& cache, const Tables& basis) {
    static const StageCosts model = StageCosts::load();
    std::vector<int> row_q(rows.groups.size()), col_q(cols.groups.size());
    double ms = 0;
    for (std::size_t i = 0; i < rows.groups.size(); ++i) {
        const auto& r = rows.groups[i];
        for (std::size_t j = 0; j < cols.groups.size(); ++j) {
            const auto& c = cols.groups[j];
            const int q = get_channels(r.width,c.width,k,cache,basis);
            const double outputs = static_cast<double>(r.count) * c.count;
            if (q < 0) {
                ms += model.wide[0] + model.wide[1] * (outputs * k / 1e9)
                    + model.wide[2] * (k / 1e3);
                continue;
            }
            if (q > 0) {
                const double pm = r.pad, pn = c.pad;
                const double bytes = q * ((pm + pn) * kpad + 4 * pm * pn);
                ms += model.gemm[0] + model.gemm[1] * (pm * pn * kpad * q / 1e9)
                    + model.gemm[2] * (bytes / 1e6);
            }
            int garner = 0;
            for (int t = 0; t < q; ++t) garner += 1 + basis.used[t] + basis.used[t+1];
            ms += model.recover[0] + outputs / 1e6 * (model.recover[1] * garner + model.recover[2]);
            row_q[i] = std::max(row_q[i],q);
            col_q[j] = std::max(col_q[j],q);
        }
    }
    auto pack_cost = [&](const Partition& side, const std::vector<int>& counts) {
        double cost = 0;
        for (std::size_t i = 0; i < counts.size(); ++i)
            if (counts[i]) cost += model.pack[0] + model.pack[1] *
                (static_cast<double>(side.groups[i].pad) * kpad * counts[i] / 1e6);
        return cost;
    };
    return ms + pack_cost(rows,row_q) + pack_cost(cols,col_q);
}
