// Private GpuMethods members. Tuning is scoped to this object, which gpu_bench
// constructs per input file. Every replay recomputes and certifies all dots.
    detail::repair::Workspace work_;
    struct Trial {
        int q, cap;
        double ratio;
    };
    using TrialKey = std::array<int,6>;
    std::map<TrialKey,Trial> choices_;
    std::size_t repairs_ = 0;
    int truncated_ = 0, forced_q_ = 0;

    Trial make_trial(int q) const {
        int cap = 0;
        for (;;) {
            const int need = detail::channels(cap+1,cap+1,k_,basis_);
            if (need < 1 || need > q) break;
            ++cap;
        }
        // The highest set bit alone is a lower bound on P_q. Thus the
        // power-of-two ratio is an exact upward bound for 2^122 / P_q.
        const int limbs = basis_.used[q];
        unsigned high = basis_.product[q][limbs-1];
        int bit = 32*(limbs-1);
        while (high >>= 1) ++bit;
        return {q,cap,std::ldexp(1.,ozgpu::direct_fraction_bits-bit)};
    }

    unsigned run_trial(const double* a, const double* bt, double* out, detail::Group r,
                       detail::Group c, Trial trial) {
        const int* rows = left_.ids.value + r.id_start;
        const int* cols = right_.ids.value + c.id_start;
        const int q = trial.q;
        if (q < 0) {
            ozwide::rectangle(a,bt,out,m_,n_,k_,rows,cols,r.count,c.count);
            return 0;
        }
        const auto size = std::size_t(r.count)*c.count;
        sums_.reserve(std::max<std::size_t>(1,std::size_t(r.pad)*c.pad*q));
        if (!trial.cap) {
            if (q) {
                r.channels = c.channels = q;
                left_.packed.reserve(std::size_t(r.pad)*kpad_*q);
                right_.packed.reserve(std::size_t(c.pad)*kpad_*q);
                left_.pack_group(a,r,k_,kpad_);
                right_.pack_group(bt,c,k_,kpad_);
                run_residue_gemm(r,c,q,0,r.pad);
            }
            detail::cuda_check(ozgpu::recover(sums_.value,r.pad,c.pad,r.count,c.count,q,rows,cols,
                left_.scale.value,right_.scale.value,out,n_), "exact rectangle");
            return 0;
        }
        work_.zero.reserve(std::max(r.count,c.count));
        detail::cuda_check(cudaMemset(work_.zero.value,0,sizeof(int)*std::max(r.count,c.count)), "zero shifts");
        work_.queue.reserve(size);
        work_.count.reserve(1);
        work_.prepare(a,k_,kpad_,left_,r,trial.cap,q,work_.x);
        work_.prepare(bt,k_,kpad_,right_,c,trial.cap,q,work_.y);
        run_residue_gemm(r,c,q,0,r.pad);
        detail::cuda_check(cudaMemset(work_.count.value,0,sizeof(unsigned)), "reset repair count");
        detail::repair::certify<<<unsigned((size+127)/128),128>>>(sums_.value,r.pad,c.pad,r.count,c.count,
            q,trial.ratio,work_.x.shift.value,work_.y.shift.value,work_.x.norms.value,work_.y.norms.value,
            out,n_,rows,cols,work_.queue.value,work_.count.value);
        detail::cuda_check(cudaGetLastError(), "certify truncated dot");
        unsigned count = 0;
        detail::cuda_check(cudaMemcpy(&count,work_.count.value,sizeof(count),cudaMemcpyDeviceToHost),
                           "read repair count");
        if (count) ozwide::dispatch(a,bt,out,n_,k_,
            detail::repair::Pending{work_.queue.value,rows,cols,unsigned(c.count)},count);
        return count;
    }

    void repeated(const double* a, const double* bt, double* out, const detail::Partition& rows,
                  const detail::Partition& cols, const std::vector<int>& qplan) {
        left_.upload_ids(rows);
        right_.upload_ids(cols);
        fallback_count_ = 0;
        std::size_t pos = 0;
        for (const auto& r : rows.groups) for (const auto& c : cols.groups) {
            const int exact = qplan[pos++];
            const TrialKey key{r.id_start,c.id_start,r.count,c.count,r.width,c.width};
            Trial winner{exact,0,0};
            const auto it = choices_.find(key);
            if (forced_q_) {
                const auto forced = make_trial(forced_q_);
                if (forced.cap && exact && std::size_t(r.count)*c.count <= UINT_MAX) winner = forced;
            } else if (it != choices_.end()) {
                winner = it->second;
            } else if ((exact > 18 || exact < 0) && std::size_t(r.count)*c.count <= UINT_MAX) {
                std::vector<Trial> trials{winner};
                for (int q : {18,20,22}) {
                    if (exact > 0 && q >= exact) continue;
                    const auto candidate = make_trial(q);
                    if (candidate.cap) trials.push_back(candidate);
                }
                using Clock = std::chrono::steady_clock;
                const auto start = Clock::now();
                double best = std::numeric_limits<double>::infinity();
                const int old_calls = batch_calls_, old_products = low_precision_products_;
                for (auto t : trials) {
                    std::array<double,3> ms{};
                    unsigned pending = 0;
                    for (int i = -1; i < 3; ++i) {
                        const auto before = Clock::now();
                        pending = run_trial(a,bt,out,r,c,t);
                        detail::cuda_check(cudaStreamSynchronize(nullptr),"time exact repair");
                        if (i >= 0) ms[i] = std::chrono::duration<double,std::milli>(Clock::now()-before).count();
                    }
                    std::sort(ms.begin(), ms.end());
                    std::fprintf(stderr,"pilot row=%d col=%d q=%d cap=%d repairs=%u median_ms=%.6f\n",
                                 r.id_start,c.id_start,t.q,t.cap,pending,ms[1]);
                    if (ms[1] < best) {
                        best = ms[1];
                        winner = t;
                    }
                }
                batch_calls_ = old_calls;
                low_precision_products_ = old_products;
                choices_.emplace(key,winner);
                std::fprintf(stderr,"tune row=%d col=%d winner=%d cap=%d setup_ms=%.6f\n",
                             r.id_start,c.id_start,winner.q,winner.cap,
                             std::chrono::duration<double,std::milli>(Clock::now()-start).count());
            }
            repairs_ += run_trial(a,bt,out,r,c,winner);
            truncated_ += winner.cap > 0;
            fallback_count_ += winner.q < 0;
        }
        detail::cuda_check(cudaStreamSynchronize(nullptr),"finish repeated product");
    }
