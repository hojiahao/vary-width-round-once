#pragma once

#include "gpu_residue.cuh"
#include "gpu_wide.cuh"
#include <cublas_v2.h>
#ifdef OZAKI_ENABLE_LT_DISPATCH
#include <cublasLt.h>
#endif
#include <cuda_runtime.h>

#ifdef OZAKI_ENABLE_PLANNER_TIMING
#include <chrono>
#endif
#ifdef OZAKI_ENABLE_HISTOGRAM_SELECTOR
#include "short_dot_selector.hpp"
#include <numeric>
#endif
#ifdef OZAKI_ENABLE_ADAPTIVE_SELECTOR
#include "planner_dp.hpp"
#include <cstdio>
#include <chrono>
#endif
#if defined(OZAKI_ENABLE_TIMED_SELECTOR) || defined(OZAKI_ENABLE_ADAPTIVE_SELECTOR)
#include <cstdlib>
#include <fstream>
#include <cmath>
#endif
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstddef>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#if defined(OZAKI_ENABLE_WIDE_BUCKETS) && !defined(OZAKI_ENABLE_MERGED_WIDE)
#error "Wide buckets require OZAKI_ENABLE_MERGED_WIDE"
#endif

namespace ozbench {

enum class Method {
    global, tile16, group8, native, automatic, group4, group16, group32, automatic_mixed, automatic_timed,
#ifdef OZAKI_ENABLE_HISTOGRAM_SELECTOR
    automatic_hist, automatic_hist32, width_rule, automatic_short_dot,
#endif
#ifdef OZAKI_ENABLE_ADAPTIVE_SELECTOR
    automatic_dp, automatic_joint, automatic_prefix,
#if OZAKI_ENABLE_DIRECT_CRT
    automatic_repair,
#endif
#endif
};

namespace detail {
inline void cuda_check(cudaError_t status, const char* what) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}

inline void blas_check(cublasStatus_t status, const char* what) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(what) + ": cuBLAS status " + std::to_string(status));
}

class BlasHandle {
public:
    BlasHandle() { blas_check(cublasCreate(&value), "cublasCreate"); }
    ~BlasHandle() { cublasDestroy(value); }
    BlasHandle(const BlasHandle&) = delete;
    BlasHandle& operator=(const BlasHandle&) = delete;
    cublasHandle_t value{};
};

template <class T> class Buffer {
public:
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { if (value) cudaFree(value); }
    void reserve(std::size_t count) {
        if (count <= capacity) return;
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T))
            throw std::length_error("device buffer exceeds size_t");
        T* fresh{};
        cuda_check(cudaMalloc(reinterpret_cast<void**>(&fresh), count * sizeof(T)), "cudaMalloc");
        if (value) cudaFree(value);
        value = fresh;
        capacity = count;
    }
    T* value{};
private:
    std::size_t capacity{};
};

inline int padded(int n, int unit) {
    if (n <= 0 || n > std::numeric_limits<int>::max() - (unit - 1))
        throw std::range_error("dimensions must be positive and fit the padded cuBLAS int API");
    return (n + unit - 1) / unit * unit;
}

struct Group {
    int width{};
    int count{};
    int pad{};
    int id_start{};
    int channels{};
    std::size_t plane_start{};
};

struct Partition {
    std::vector<Group> groups;
    std::vector<int> ids;
    std::size_t elements{};
};

using ConfigCache = std::map<std::pair<int, int>, int>;

// Build the strict signed CRT bound 2*k*(2^a-1)*(2^b-1). The last
// word allows multiplication by 2*k without overflowing the comparison.
inline int channels(int a, int b, int k, const ozgpu::Tables& tables) {
    if (!a || !b) return 0;
    if (a + b > 32 * ozgpu::limbs ||
        static_cast<long long>(k) * 125 * 125 > std::numeric_limits<int>::max()) return -1;
    using Wide = std::array<std::uint32_t, ozgpu::limbs + 1>;
    Wide value{}, sub{};
    for (int i = 0; i < a; ++i) {
        value[(i+b)/32] |= 1u << ((i+b)%32);
        sub[i/32] |= 1u << (i%32);
    }
    std::uint64_t borrow = 0;
    for (std::size_t w = 0; w < value.size(); ++w) {
        const std::uint64_t minuend = value[w];
        const std::uint64_t subtrahend = static_cast<std::uint64_t>(sub[w]) + borrow;
        value[w] = static_cast<std::uint32_t>(minuend - subtrahend);
        borrow = minuend < subtrahend;
    }
    std::uint64_t carry = 0;
    for (auto& word : value) {
        const std::uint64_t product = word * (2ULL * k) + carry;
        word = static_cast<std::uint32_t>(product);
        carry = product >> 32;
    }
    if (value.back() || carry) return -1;
    for (int q = 1; q <= ozgpu::max_q; ++q) {
        for (int w = ozgpu::limbs-1; w >= 0; --w) {
            if (tables.product[q][w] > value[w]) return q;
            if (tables.product[q][w] < value[w]) break;
        }
    }
    return -1;
}

inline int get_channels(int a, int b, int k, ConfigCache& cache, const ozgpu::Tables& tables) {
    auto [it, inserted] = cache.emplace(std::make_pair(std::min(a,b), std::max(a,b)), 0);
    if (inserted) it->second = channels(a, b, k, tables);
    return it->second;
}

inline Partition partition(const std::vector<int>& widths, Method method) {
    int bucket_width = 0;
    switch (method) {
        case Method::group4: bucket_width = 4; break;
        case Method::group8: bucket_width = 8; break;
        case Method::group16: bucket_width = 16; break;
        case Method::group32: bucket_width = 32; break;
        default: break;
    }
    std::map<int, std::vector<int>> by_key;
    for (int i = 0; i < static_cast<int>(widths.size()); ++i) {
        int key = 0;
        if (method == Method::tile16) key = i / 16;
        if (bucket_width) key = (widths[i] + bucket_width - 1) / bucket_width;
        by_key[key].push_back(i);
    }
    Partition p;
    p.ids.reserve(widths.size());
    for (const auto& entry : by_key) {
        const auto& ids = entry.second;
        Group g;
        g.count = static_cast<int>(ids.size());
        // 16 rows per tile; hence all operand pointers for GEMM remain aligned.
        g.pad = padded(g.count, 16);
        g.id_start = static_cast<int>(p.ids.size());
        for (int index : ids) g.width = std::max(g.width, widths[index]);
        p.groups.push_back(g);
        p.ids.insert(p.ids.end(), ids.begin(), ids.end());
    }
    return p;
}

#ifdef OZAKI_ENABLE_WIDE_BUCKETS
// Width bins are ordered. A suffix that is already wide against the
// narrowest positive opposite bin is wide against every positive bin.
// A zero bin stays separate, and the permutation is never rewritten.
inline void merge_wide_suffix(Partition& side, const Partition& opposite, int k,
                              ConfigCache& cache, const ozgpu::Tables& basis) {
    auto& groups = side.groups;
    if (groups.size() < 2) return;
    const auto first_positive = std::find_if(opposite.groups.begin(), opposite.groups.end(),
                                             [](const Group& group) { return group.width > 0; });
    if (first_positive == opposite.groups.end()) return;
    auto start = groups.size();
    while (start && get_channels(groups[start-1].width, first_positive->width, k, cache, basis) < 0)
        --start;
    if (groups.size() - start < 2) return;
    Group& tail = groups[start];
    tail.width = groups.back().width;
    tail.count = static_cast<int>(side.ids.size()) - tail.id_start;
    tail.pad = padded(tail.count, 16);
    groups.resize(start + 1);
}
#endif

// Both costs use the padded dimensions actually sent to cuBLAS. Constants
// were frozen on the A100 controls before the held-out rectangles were run.
inline bool prefer_grouped(const Partition& rows, const Partition& cols,
                           int m, int n, int k, int kpad, ConfigCache& cache,
                           const ozgpu::Tables& basis, double* cost = nullptr) {
    const auto rectangles = rows.groups.size() * cols.groups.size();
    if (rectangles == 1) return false;
    const int wide = get_channels(rows.groups.back().width, cols.groups.back().width, k, cache, basis);
    if (wide <= 0) return false;
    const double uniform = static_cast<double>(padded(m,16)) * padded(n,16) * kpad * wide;
    double grouped = 0.0;
    for (const auto& r : rows.groups) {
        for (const auto& c : cols.groups) {
            const int q = get_channels(r.width,c.width,k,cache,basis);
            if (q < 0) return false;
            grouped += static_cast<double>(r.pad) * c.pad * kpad * q;
        }
    }
    const double overhead = 350000000.0 * (rectangles - 1);
    if (cost) *cost = grouped + overhead;
    return uniform - grouped > 0.06 * uniform + overhead;
}

#ifdef OZAKI_ENABLE_HISTOGRAM_SELECTOR
// A finite binary64 row spans at most bits -1074 through +1023. Bin 0
// contains only zero rows. Each bin retains its observed maximum width.
constexpr int histogram_size = 1 + (2098 + 7) / 8;

inline Partition histogram_groups(const std::vector<int>& widths, int bucket) {
    struct Bin { int width{}, count{}; };
    std::array<Bin, histogram_size> bins{};
    int last = 0;
    for (int width : widths) {
        const int key = (width + bucket - 1) / bucket;
        auto& bin = bins[key];
        bin.width = std::max(bin.width, width);
        ++bin.count;
        last = std::max(last, key);
    }
    Partition p;
    int offset = 0;
    for (int key = 0; key <= last; ++key) {
        const auto& bin = bins[key];
        if (!bin.count) continue;
        p.groups.push_back({bin.width, bin.count, padded(bin.count, 16), offset});
        offset += bin.count;
    }
    return p;
}

// Materialize only the winner, in the same stable order as partition().
inline void fill_histogram_ids(Partition& p, const std::vector<int>& widths, Method selected) {
    const int count = static_cast<int>(widths.size());
    p.ids.resize(count);
    if (selected == Method::global) {
        const int width = p.groups.back().width;
        p.groups.assign(1, Group{width, count, padded(count, 16), 0});
        std::iota(p.ids.begin(), p.ids.end(), 0);
        return;
    }
    const int bucket = selected == Method::group8 ? 8 : 32;
    std::array<int, histogram_size> cursor;
    for (const auto& group : p.groups)
        cursor[(group.width + bucket - 1) / bucket] = group.id_start;
    for (int i = 0; i < count; ++i) {
        const int key = (widths[i] + bucket - 1) / bucket;
        p.ids[cursor[key]++] = i;
    }
}

inline Method histogram_plan(const std::vector<int>& left, const std::vector<int>& right,
                             int k, int kpad, ConfigCache& cache, const ozgpu::Tables& basis,
                             bool include32, Partition& rows, Partition& cols, int cutoff = 0) {
    const int m = static_cast<int>(left.size()), n = static_cast<int>(right.size());
    rows = histogram_groups(left, 8);
    cols = histogram_groups(right, 8);
    double best = 0;
    Method selected = prefer_grouped(rows, cols, m, n, k, kpad, cache, basis, &best)
        ? Method::group8 : Method::global;
    if (include32) {
        auto coarse_rows = histogram_groups(left, 32);
        auto coarse_cols = histogram_groups(right, 32);
        double cost = 0;
        const bool coarse = prefer_grouped(coarse_rows, coarse_cols, m, n, k, kpad, cache, basis, &cost);
        if (coarse && (selected == Method::global || cost < best)) {
            selected = Method::group32;
        } else if (cutoff && selected == Method::global && k <= 256) {
            const int q = get_channels(rows.groups.back().width, cols.groups.back().width, k, cache, basis);
            selected = short_dot_plan(selected, k, q, cutoff);
        }
        if (selected == Method::group32) {
            rows = std::move(coarse_rows);
            cols = std::move(coarse_cols);
        }
    }
    fill_histogram_ids(rows, left, selected);
    fill_histogram_ids(cols, right, selected);
    return selected;
}
#endif

// Work proxy for choosing a physical plan. The execution path still checks
// the original strict CRT bound for every rectangle in the selected plan.
inline double mixed_plan_cost(const Partition& rows, const Partition& cols,
                              int k, int kpad, ConfigCache& cache,
                              const ozgpu::Tables& basis) {
    constexpr double wide_weight = 2.0 * ozgpu::max_q;
    constexpr double extra_rectangle_cost = 350000000.0;
    const auto rectangles = rows.groups.size() * cols.groups.size();
    double work = extra_rectangle_cost * (rectangles - 1);
    for (const auto& r : rows.groups) {
        for (const auto& c : cols.groups) {
            const int q = get_channels(r.width,c.width,k,cache,basis);
            if (q < 0) {
                work += static_cast<double>(r.count) * c.count * k * wide_weight;
            } else {
                work += static_cast<double>(r.pad) * c.pad * kpad * q;
            }
        }
    }
    return work;
}

#if defined(OZAKI_ENABLE_TIMED_SELECTOR) || defined(OZAKI_ENABLE_ADAPTIVE_SELECTOR)
#include "planner_time.cuh"
#endif

#ifdef OZAKI_ENABLE_ADAPTIVE_SELECTOR
inline Partition ordered_partition(const std::vector<int>& widths, const ozadaptive::Axis& bins) {
    Partition result;
    result.ids = ozadaptive::ordered_ids(widths, bins);
    int offset = 0;
    for (auto b : bins) {
        result.groups.push_back({b.width, b.count, padded(b.count,16), offset});
        offset += b.count;
    }
    return result;
}

inline Method adaptive_plan(const std::vector<int>& left, const std::vector<int>& right,
                            int k, ConfigCache& cache, const ozgpu::Tables& basis,
                            Partition& rows, Partition& cols, bool joint, bool panels) {
    static const auto model = StageCosts::load();
    std::vector<int> garner(ozgpu::max_q + 1);
    for (int i = 0; i < ozgpu::max_q; ++i)
        garner[i+1] = garner[i] + 1 + basis.used[i] + basis.used[i+1];
    auto channels_for = [&](int a, int b) { return get_channels(a,b,k,cache,basis); };
    bool merged = false;
#ifdef OZAKI_ENABLE_MERGED_WIDE
    merged = !panels && left.size() * right.size() <= ozwide::max_batch_dots;
#endif
    ozadaptive::Planner planner(model, channels_for, k, garner, merged);
    const auto a = ozadaptive::histogram(left), b = ozadaptive::histogram(right);
    const auto plan = joint ? planner.choose_joint(a,b).plan : planner.choose(a,b);
    rows = ordered_partition(left, plan.rows);
    cols = ordered_partition(right, plan.cols);
    if (!plan.bin) return Method::global;
    if (plan.bin == 8) return Method::group8;
    if (plan.bin == 32) return Method::group32;
    return joint ? Method::automatic_joint : Method::automatic_dp;
}
#endif

inline void assign_offsets(Partition& p, int kpad) {
    for (auto& g : p.groups) {
        g.plane_start = p.elements;
        p.elements += static_cast<std::size_t>(g.pad) * kpad * g.channels;
    }
}

// An opt-in second stream for independent left/right packing. The event
// explicitly orders the uploads even under per-thread default streams.
struct PackStream {
    cudaStream_t stream{};
    cudaEvent_t ready{};
    void enable() {
        if (!stream) cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create pack stream");
        if (!ready) cuda_check(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming), "create pack event");
    }
    ~PackStream() {
        if (ready) cudaEventDestroy(ready);
        if (stream) cudaStreamDestroy(stream);
    }
};

struct Side {
    Buffer<int> width, scale, ids;
    Buffer<signed char> packed;
    std::vector<int> host_width;

    void reserve(int n) {
        width.reserve(n);
        scale.reserve(n);
        ids.reserve(n);
        host_width.resize(n);
    }
    void read_widths() {
        cuda_check(cudaMemcpy(host_width.data(), width.value, host_width.size() * sizeof(int),
                              cudaMemcpyDeviceToHost), "read exponent widths");
    }
    void upload_ids(const Partition& p) {
        cuda_check(cudaMemcpy(ids.value, p.ids.data(), p.ids.size() * sizeof(int),
                              cudaMemcpyHostToDevice), "upload row or column permutation");
    }
    void pack_group(const double* x, const Group& g, int k, int kpad, cudaStream_t stream = 0) {
        if (!g.channels) return;
        cuda_check(ozgpu::pack(x, k, scale.value, ids.value + g.id_start,
                               g.count, g.pad, kpad, g.channels, packed.value + g.plane_start, stream),
                   "permute and encode residues");
    }
    void pack_groups(const double* x, const Partition& p, int k, int kpad) {
        packed.reserve(std::max<std::size_t>(1, p.elements));
        upload_ids(p);
        for (const auto& g : p.groups) {
            pack_group(x,g,k,kpad);
        }
    }
};

#if defined(OZAKI_ENABLE_ADAPTIVE_SELECTOR) && OZAKI_ENABLE_DIRECT_CRT
#include "gpu_truncated.cuh"
#endif
#ifdef OZAKI_ENABLE_LT_DISPATCH
#include "gpu_lt_dispatch.cuh"
#endif
}  // namespace detail

// Inputs remain device-resident, A stored row-major m x k and B-transpose
// row-major n x k. Every run rescans and replans; only storage is reusable.
// The caller should warm up each scheme before measuring the steady state.
class GpuMethods {
public:
    GpuMethods(int m, int n, int k, int max_slab_rows = std::numeric_limits<int>::max(),
               int panel_size = 0)
        : m_(m), n_(n), k_(k), kpad_(detail::padded(k,32)), max_slab_rows_(max_slab_rows),
          panel_size_(panel_size) {
        detail::padded(m,16);
        detail::padded(n,16);
        if (max_slab_rows_ != std::numeric_limits<int>::max() &&
            (max_slab_rows_ < 16 || max_slab_rows_ % 16))
            throw std::invalid_argument("slab rows must be a positive multiple of 16");
        if (panel_size_ < 0 || panel_size_ % 16 ||
            (panel_size_ && max_slab_rows_ != std::numeric_limits<int>::max()))
            throw std::invalid_argument("panel size must be a multiple of 16 and used without slab rows");
        detail::cuda_check(ozgpu::setup(), "initialize GPU CRT constants");
        detail::cuda_check(cudaMemcpyFromSymbol(&basis_, ozgpu::tables, sizeof(basis_)),
                           "read modulus products for host planner");
        left_.reserve(m);
        right_.reserve(n);
    }

    void set_schedule(int batch, bool overlap) {
        if (batch < 1 || batch > ozgpu::max_q) throw std::invalid_argument("channel batch must be 1..54");
        channel_batch_ = batch;
        if (overlap) packing_.enable();
        overlap_ = overlap;
    }

#ifdef OZAKI_ENABLE_LT_DISPATCH
    void set_dispatch(detail::LtDispatch* dispatch) { dispatch_ = dispatch; }
#endif

#if defined(OZAKI_ENABLE_ADAPTIVE_SELECTOR) && OZAKI_ENABLE_DIRECT_CRT
    void force_repair_channels(int q) {
        if (q != 0 && q != 18 && q != 20 && q != 22)
            throw std::invalid_argument("expected 0, 18, 20 or 22 repair channels");
        forced_q_ = q;
    }
    std::size_t repaired_outputs() const { return repairs_; }
    int truncated_rectangles() const { return truncated_; }
#endif
    int fallback_rectangles() const { return fallback_count_; }
    Method selected() const { return selected_; }
    int batch_calls() const { return batch_calls_; }
    int low_precision_products() const { return low_precision_products_; }
#ifdef OZAKI_ENABLE_HISTOGRAM_SELECTOR
    // The last non-native run populated both host width arrays.
    int uniform_channels() const {
        const auto& left = left_.host_width;
        const auto& right = right_.host_width;
        return detail::channels(*std::max_element(left.begin(), left.end()),
                                *std::max_element(right.begin(), right.end()), k_, basis_);
    }
#endif
#ifdef OZAKI_ENABLE_PLANNER_TIMING
    double planning_us() const { return planning_us_; }
#endif

    void run(Method method, const double* a, const double* bt, double* out) {
#ifdef OZAKI_ENABLE_PLANNER_TIMING
        planning_us_ = 0;
#endif
        selected_ = method;
#if defined(OZAKI_ENABLE_ADAPTIVE_SELECTOR) && OZAKI_ENABLE_DIRECT_CRT
        repairs_ = 0;
        truncated_ = 0;
#endif
        fallback_count_ = 0;
        batch_calls_ = 0;
        low_precision_products_ = 0;
        if (method == Method::native) {
            const double one = 1.0, zero = 0.0;
            // C row-major = C^T column-major. The two row storages are (k,n) and (k,m).
            detail::blas_check(cublasDgemm(blas_.value, CUBLAS_OP_T, CUBLAS_OP_N,
                                          n_, m_, k_, &one, bt, k_, a, k_, &zero, out, n_),
                               "native DGEMM");
            detail::cuda_check(cudaStreamSynchronize(nullptr), "finish native DGEMM");
            return;
        }
        detail::cuda_check(ozgpu::scan(a, m_, k_, left_.width.value, left_.scale.value), "scan A");
        detail::cuda_check(ozgpu::scan(bt, n_, k_, right_.width.value, right_.scale.value), "scan B");
        left_.read_widths();
        right_.read_widths();

#ifdef OZAKI_ENABLE_PLANNER_TIMING
        const auto planning_start = std::chrono::steady_clock::now();
#endif
        detail::ConfigCache cache;
        const bool large_product = static_cast<double>(m_) * n_ * k_ >= 64000000.0;
        const bool evaluate_buckets = method == Method::automatic && large_product;
        if (method == Method::automatic) selected_ = evaluate_buckets ? Method::group8 : Method::global;
        if (method == Method::automatic_mixed) selected_ = Method::global;
        detail::Partition rows, cols;
#ifdef OZAKI_ENABLE_HISTOGRAM_SELECTOR
        if (method == Method::width_rule) {
            const int q = uniform_channels();
            selected_ = (q < 0 || q >= 32 || k_ <= 256) ? Method::group32 : Method::global;
        }
        const bool short_dot = method == Method::automatic_short_dot;
        const bool hist = method == Method::automatic_hist || method == Method::automatic_hist32 || short_dot;
        if (hist) selected_ = Method::global;
        if (short_dot && !large_product && k_ <= 256)
            selected_ = short_dot_plan(selected_, k_, uniform_channels(), short_dot_q_cutoff);
        if (hist && large_product) {
            selected_ = detail::histogram_plan(left_.host_width, right_.host_width, k_, kpad_,
                                                cache, basis_, method != Method::automatic_hist,
                                                rows, cols, short_dot ? short_dot_q_cutoff : 0);
        } else
#endif
#ifdef OZAKI_ENABLE_ADAPTIVE_SELECTOR
        if (method == Method::automatic_dp || method == Method::automatic_joint ||
            method == Method::automatic_prefix
#if OZAKI_ENABLE_DIRECT_CRT
            || method == Method::automatic_repair
#endif
        ) {
            if (method != Method::automatic_joint &&
                (panel_size_ || max_slab_rows_ != std::numeric_limits<int>::max()))
                throw std::invalid_argument("adaptive selection requires the full rectangle execution path");
            selected_ = detail::adaptive_plan(left_.host_width, right_.host_width, k_, cache,
                                              basis_, rows, cols, method != Method::automatic_dp, panel_size_ != 0);
        } else
#endif
        {
            rows = detail::partition(left_.host_width, selected_);
            cols = detail::partition(right_.host_width, selected_);
        }
        if (evaluate_buckets && !detail::prefer_grouped(rows,cols,m_,n_,k_,kpad_,cache,basis_)) {
            selected_ = Method::global;
            rows = detail::partition(left_.host_width, selected_);
            cols = detail::partition(right_.host_width, selected_);
        }
        if (method == Method::automatic_mixed && large_product) {
            // Retain uniform unless a grouped proxy clears the legacy 6% margin.
            // Evaluating coarse bins first breaks exact ties in their favor.
            double best = 0.94 * detail::mixed_plan_cost(rows,cols,k_,kpad_,cache,basis_);
            for (Method candidate : {Method::group32, Method::group8}) {
                auto candidate_rows = detail::partition(left_.host_width, candidate);
                auto candidate_cols = detail::partition(right_.host_width, candidate);
                const double cost = detail::mixed_plan_cost(candidate_rows,candidate_cols,
                                                           k_,kpad_,cache,basis_);
                if (cost < best) {
                    best = cost;
                    selected_ = candidate;
                    rows = std::move(candidate_rows);
                    cols = std::move(candidate_cols);
                }
            }
        }
        if (method == Method::automatic_timed) {
#if defined(OZAKI_ENABLE_TIMED_SELECTOR) || defined(OZAKI_ENABLE_ADAPTIVE_SELECTOR)
            if (panel_size_ || max_slab_rows_ != std::numeric_limits<int>::max())
                throw std::invalid_argument("calibrated selection requires the full rectangle execution path");
            selected_ = Method::global;
            double best = detail::calibrated_cost(rows, cols, k_, kpad_, cache, basis_);
            for (Method candidate : {Method::group32, Method::group8}) {
                auto trial_rows = detail::partition(left_.host_width, candidate);
                auto trial_cols = detail::partition(right_.host_width, candidate);
                if (trial_rows.groups.size() == 1 && trial_cols.groups.size() == 1) continue;
                const double cost = detail::calibrated_cost(trial_rows, trial_cols, k_, kpad_, cache, basis_);
                if (cost < best) {
                    best = cost;
                    selected_ = candidate;
                    rows = std::move(trial_rows);
                    cols = std::move(trial_cols);
                }
            }
#else
            throw std::invalid_argument("build with OZAKI_ENABLE_TIMED_SELECTOR to use the timing model");
#endif
        }
#ifdef OZAKI_ENABLE_MERGED_WIDE
        std::vector<ozwide::WideRange> wide_ranges;
        const bool can_batch = !panel_size_ &&
            static_cast<std::size_t>(m_) * n_ <= ozwide::max_batch_dots;
#ifdef OZAKI_ENABLE_WIDE_BUCKETS
        if (can_batch && selected_ != Method::tile16 && selected_ != Method::global) {
            detail::merge_wide_suffix(rows, cols, k_, cache, basis_);
            detail::merge_wide_suffix(cols, rows, k_, cache, basis_);
        }
#endif
#endif
        std::vector<int> qplan;
        qplan.reserve(rows.groups.size() * cols.groups.size());
        std::size_t largest = 1;
        for (auto& r : rows.groups) {
            for (auto& c : cols.groups) {
                const int q = detail::get_channels(r.width, c.width, k_, cache, basis_);
                qplan.push_back(q);
#ifdef OZAKI_ENABLE_MERGED_WIDE
                if (can_batch && q < 0) {
                    if (fallback_count_ == std::numeric_limits<int>::max())
                        throw std::length_error("too many wide rectangles");
                    ++fallback_count_;  // Logical rectangles, independent of dispatch count.
                    const auto dots = static_cast<std::size_t>(r.count) * c.count;
                    const auto end = (wide_ranges.empty() ? 0 : wide_ranges.back().end) + dots;
                    // Adjacent wide column groups share this row permutation.
                    // Stop at every residue or zero rectangle, even for unsorted tiles.
                    if (!wide_ranges.empty() && wide_ranges.back().row_start == r.id_start &&
                        wide_ranges.back().col_start + wide_ranges.back().cols == c.id_start) {
                        wide_ranges.back().end = end;
                        wide_ranges.back().cols += c.count;
                    } else {
                        wide_ranges.push_back({end, r.id_start, c.id_start, c.count});
                    }
                }
#endif
                if (q <= 0) continue;
                r.channels = std::max(r.channels, q);
                c.channels = std::max(c.channels, q);
                const int slab_pad = std::min(r.pad, max_slab_rows_);
                largest = std::max(largest, static_cast<std::size_t>(slab_pad) * c.pad * q);
            }
        }
#ifdef OZAKI_ENABLE_PLANNER_TIMING
        planning_us_ = std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - planning_start).count();
#endif
#ifdef OZAKI_ENABLE_ADAPTIVE_SELECTOR
#if OZAKI_ENABLE_DIRECT_CRT
        if (method == Method::automatic_repair) {
            repeated(a,bt,out,rows,cols,qplan);
            return;
        }
#endif
        if (method == Method::automatic_prefix && qplan.size() > 1 &&
            *std::min_element(qplan.begin(),qplan.end()) > 0) {
            run_prefix(a,bt,out,rows,cols,qplan,largest);
            return;
        }
#endif
        if (panel_size_) {
            run_panels(a,bt,out,rows,cols,qplan);
            detail::cuda_check(cudaStreamSynchronize(nullptr), "finish panels");
            return;
        }
#ifdef OZAKI_ENABLE_MERGED_WIDE
        if (can_batch && static_cast<std::size_t>(fallback_count_) == qplan.size()) {
            // Every output uses the same arithmetic. Natural order skips both permutations.
            ozwide::rectangle(a,bt,out,m_,n_,k_,nullptr,nullptr,m_,n_);
            detail::cuda_check(cudaStreamSynchronize(nullptr), "finish all-wide product");
            return;
        }
        if (fallback_count_ > 1) {
#if OZAKI_TILED_WIDE
            ozwide::index_tiles(wide_ranges);
#endif
            wide_schedule_.reserve(wide_ranges.size());
            detail::cuda_check(cudaMemcpy(wide_schedule_.value, wide_ranges.data(),
                wide_ranges.size() * sizeof(ozwide::WideRange), cudaMemcpyHostToDevice),
                "upload wide ranges");
        }
#endif
        // Prepare each input group once, to the largest q any of its CRT rectangles uses.
        detail::assign_offsets(rows, kpad_);
        detail::assign_offsets(cols, kpad_);
        if (overlap_) {
            left_.packed.reserve(std::max<std::size_t>(1, rows.elements));
            right_.packed.reserve(std::max<std::size_t>(1, cols.elements));
            left_.upload_ids(rows);
            right_.upload_ids(cols);
            detail::cuda_check(cudaEventRecord(packing_.ready), "record upload");
            detail::cuda_check(cudaStreamWaitEvent(packing_.stream, packing_.ready), "order pack reads");
            for (const auto& g : cols.groups) right_.pack_group(bt,g,k_,kpad_,packing_.stream);
            for (const auto& g : rows.groups) left_.pack_group(a,g,k_,kpad_);
            detail::cuda_check(cudaStreamSynchronize(packing_.stream), "finish right pack");
        } else {
            left_.pack_groups(a, rows, k_, kpad_);
            right_.pack_groups(bt, cols, k_, kpad_);
        }
        sums_.reserve(largest);
        std::size_t i = 0;
        for (const auto& r : rows.groups) {
            for (const auto& c : cols.groups) {
                int q = qplan[i++];
                if (q < 0) {
#ifdef OZAKI_ENABLE_MERGED_WIDE
                    if (fallback_count_ > 1 && can_batch) continue;
                    if (!can_batch) ++fallback_count_;
#else
                    ++fallback_count_;
#endif
                    ozwide::rectangle(a, bt, out, m_, n_, k_,
                        left_.ids.value + r.id_start, right_.ids.value + c.id_start,
                        r.count, c.count);
                    continue;
                }
                // Slice only output rows. Packing and the CRT precision decision
                // span the original group; every inner product still uses all K terms.
                int first = 0;
                while (first < r.count) {
                    const int rows = std::min(r.count - first, max_slab_rows_);
                    const int pm = detail::padded(rows,16);
                    if (q) run_residue_gemm(r, c, q, first, pm);
                    detail::cuda_check(ozgpu::recover(sums_.value, pm, c.pad, rows, c.count,
                        q, left_.ids.value + r.id_start + first, right_.ids.value + c.id_start,
                        left_.scale.value, right_.scale.value, out, n_), "recover and scatter");
                    first += rows;
                }
            }
        }
#ifdef OZAKI_ENABLE_MERGED_WIDE
        if (can_batch && fallback_count_ > 1) {
            ozwide::WideBatch schedule{left_.ids.value, right_.ids.value,
                wide_schedule_.value, static_cast<int>(wide_ranges.size())};
#if OZAKI_TILED_WIDE
            schedule.tile_count = wide_ranges.back().tile_end;
#endif
            ozwide::dispatch(a,bt,out,n_,k_,schedule,wide_ranges.back().end);
        }
#endif
        detail::cuda_check(cudaStreamSynchronize(nullptr), "finish residue GEMM and recovery");
    }

private:
#ifdef OZAKI_ENABLE_ADAPTIVE_SELECTOR
#if OZAKI_ENABLE_DIRECT_CRT
#include "gpu_repeated.cuh"
#endif
    // Pack the shared prefix on both complete, permuted axes. Scatter the
    // planes back into each rectangle before appending its private suffix.
    void run_prefix(const double* a, const double* bt, double* out, const detail::Partition& rows,
                    const detail::Partition& cols, const std::vector<int>& qplan, std::size_t largest) {
        const int q0 = *std::min_element(qplan.begin(), qplan.end());
        const int qmax = *std::max_element(qplan.begin(), qplan.end());
        const int pm = detail::padded(m_,16), pn = detail::padded(n_,16);
        // A local GEMM may read 15 entries beyond the last *logical* group.
        // These positions are masked on recovery. Pad the global buffers too.
        if (pm > INT_MAX-16 || pn > INT_MAX-16) throw std::length_error("prefix axis too long");
        const int ma = pm+16, nb = pn+16;
        left_.upload_ids(rows);
        right_.upload_ids(cols);
        left_.packed.reserve(std::size_t(ma)*kpad_*qmax);
        right_.packed.reserve(std::size_t(nb)*kpad_*qmax);
        left_.pack_group(a,{0,m_,ma,0,qmax},k_,kpad_);
        right_.pack_group(bt,{0,n_,nb,0,qmax},k_,kpad_);
        prefix_.reserve(std::size_t(pm)*pn*q0);
        sums_.reserve(largest);
        launch_channels(left_.packed.value,right_.packed.value,ma,nb,pm,pn,q0,prefix_.value);
        std::size_t pos = 0;
        for (const auto& r : rows.groups) for (const auto& c : cols.groups) {
            const int q = qplan[pos++];
            const auto cells = std::size_t(r.pad)*c.pad;
            for (int t=0; t<q0; ++t) {
                const auto offset = (std::size_t(t)*pn+c.id_start)*pm+r.id_start;
                detail::cuda_check(cudaMemcpy2DAsync(sums_.value+cells*t,r.pad*sizeof(int),
                    prefix_.value+offset,pm*sizeof(int),r.count*sizeof(int),c.count,
                    cudaMemcpyDeviceToDevice),"slice common planes");
            }
            if (q>q0) launch_channels(
                left_.packed.value+(std::size_t(q0)*ma+r.id_start)*kpad_,
                right_.packed.value+(std::size_t(q0)*nb+c.id_start)*kpad_,ma,nb,
                r.pad,c.pad,q-q0,sums_.value+cells*q0);
            detail::cuda_check(ozgpu::recover(sums_.value,r.pad,c.pad,r.count,c.count,q,
                left_.ids.value+r.id_start,right_.ids.value+c.id_start,left_.scale.value,
                right_.scale.value,out,n_),"recover shared prefix");
        }
        detail::cuda_check(cudaStreamSynchronize(nullptr),"finish common planes");
    }
    detail::Buffer<int> prefix_;
#endif

    detail::Group panel(const detail::Group& g, int first) const {
        auto part = g;
        part.count = std::min(panel_size_, g.count-first);
        part.pad = detail::padded(part.count,16);
        part.id_start += first;
        part.plane_start = 0;
        return part;
    }

    void reserve_panel(detail::Side& side, const detail::Partition& p) {
        std::size_t elements = 1;
        for (const auto& g : p.groups)
            elements = std::max(elements, static_cast<std::size_t>(std::min(g.pad,panel_size_)) *
                                          kpad_ * g.channels);
        side.packed.reserve(elements);
        side.upload_ids(p);
    }

    void run_panels(const double* a, const double* bt, double* out, const detail::Partition& rows,
                    const detail::Partition& cols, const std::vector<int>& qplan) {
        reserve_panel(left_,rows);
        reserve_panel(right_,cols);
        // Allocate once for the largest actual panel pair. Each pair uses
        // that group's q, selected from the complete input before staging.
        std::size_t largest = 1, i = 0;
        for (const auto& r : rows.groups) {
            for (const auto& c : cols.groups) {
                const int q = qplan[i++];
                if (q > 0) largest = std::max(largest, static_cast<std::size_t>(std::min(r.pad,panel_size_)) *
                                               std::min(c.pad,panel_size_) * q);
            }
        }
        sums_.reserve(largest);
        for (std::size_t ri = 0; ri < rows.groups.size(); ++ri) {
            const auto& rg = rows.groups[ri];
            for (int row = 0; row < rg.count;) {
                auto r = panel(rg,row);
                left_.pack_group(a,r,k_,kpad_);
                for (std::size_t ci = 0; ci < cols.groups.size(); ++ci) {
                    const auto& cg = cols.groups[ci];
                    const int q = qplan[ri * cols.groups.size() + ci];
                    for (int col = 0; col < cg.count;) {
                        auto c = panel(cg,col);
                        col += c.count;
                        const int* rids = left_.ids.value + r.id_start;
                        const int* cids = right_.ids.value + c.id_start;
                        if (q < 0) {
                            ++fallback_count_;
                            ozwide::rectangle(a,bt,out,m_,n_,k_,rids,cids,r.count,c.count);
                            continue;
                        }
                        if (q) {
                            c.channels = q;
                            right_.pack_group(bt,c,k_,kpad_);
                            run_residue_gemm(r,c,q,0,r.pad);
                        }
                        detail::cuda_check(ozgpu::recover(sums_.value,r.pad,c.pad,r.count,c.count,
                            q,rids,cids,left_.scale.value,right_.scale.value,out,n_), "recover and scatter panel");
                    }
                }
                row += r.count;
            }
        }
    }

    void run_residue_gemm(const detail::Group& r, const detail::Group& c, int q,
                          int first, int pm) {
        const std::size_t row_offset = static_cast<std::size_t>(first) * kpad_;
        launch_channels(left_.packed.value + r.plane_start + row_offset,
                        right_.packed.value + c.plane_start, r.pad, c.pad,
                        pm, c.pad, q, sums_.value);
    }

    // Split only the modulus axis. Each call still accumulates the entire K.
    void launch_channels(const signed char* a, const signed char* b, int packed_m, int packed_n,
                         int pm, int pn, int q, int* result) {
        const int one = 1, zero = 0;
        const long long sa = static_cast<long long>(kpad_) * packed_m;
        const long long sb = static_cast<long long>(kpad_) * packed_n;
        const long long sc = static_cast<long long>(pm) * pn;
        for (int start = 0; start < q; start += channel_batch_) {
            const int count = std::min(q - start, channel_batch_);
            ++batch_calls_;
            low_precision_products_ += count;
            if (channel_batch_ == 1) {
                detail::blas_check(cublasGemmEx(blas_.value,CUBLAS_OP_T,CUBLAS_OP_N,pm,pn,kpad_,
                    &one,a+sa*start,CUDA_R_8I,kpad_,b+sb*start,CUDA_R_8I,kpad_,
                    &zero,result+sc*start,CUDA_R_32I,pm,CUBLAS_COMPUTE_32I,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP), "single-plane INT8 GEMM");
            } else {
                auto standard = [&] {
                    detail::blas_check(cublasGemmStridedBatchedEx(blas_.value,CUBLAS_OP_T,CUBLAS_OP_N,
                        pm,pn,kpad_,&one,a+sa*start,CUDA_R_8I,kpad_,sa,b+sb*start,CUDA_R_8I,kpad_,sb,
                        &zero,result+sc*start,CUDA_R_32I,pm,sc,count,CUBLAS_COMPUTE_32I,
                        CUBLAS_GEMM_DEFAULT_TENSOR_OP), "modular batched INT8 GEMM");
                };
#ifdef OZAKI_ENABLE_LT_DISPATCH
                if (dispatch_) {
                    dispatch_->run({pm,pn,kpad_,count,sa,sb}, a+sa*start, b+sb*start,
                                   result+sc*start, standard);
                    continue;
                }
#endif
                standard();
            }
        }
    }

    detail::PackStream packing_;
#ifdef OZAKI_ENABLE_LT_DISPATCH
    detail::LtDispatch* dispatch_ = nullptr;
#endif
    int channel_batch_ = ozgpu::max_q;
    bool overlap_ = false;
    int m_, n_, k_, kpad_, max_slab_rows_, panel_size_;
    Method selected_{Method::global};
#ifdef OZAKI_ENABLE_PLANNER_TIMING
    double planning_us_{};
#endif
    int fallback_count_{}, batch_calls_{}, low_precision_products_{};
    ozgpu::Tables basis_{};
    detail::BlasHandle blas_;
    detail::Side left_, right_;
    detail::Buffer<int> sums_;
#ifdef OZAKI_ENABLE_MERGED_WIDE
    detail::Buffer<ozwide::WideRange> wide_schedule_;
#endif
};

} // namespace ozbench
