// Same resident inputs, stream and kernels across all plans. The legacy matched
// entry points below handle upload, the frozen reference and final cleanup.
#include "paired.cu"
#include <cmath>

namespace {
struct ShapePlan {
    int m, n, k;
    Method method;
};

// Fastest total of case medians in the 2026-12-22 joint_* calibration run.
// Its rounds.csv SHA256 is recorded in selector_trial.py. New shapes use the
// nearest log2 dimensions, with lexicographic (m,n,k) tie-breaking.
constexpr ShapePlan calibration[] = {
    {64, 4096, 512, Method::group32},
    {192, 3072, 2048, Method::group32},
    {512, 8192, 1024, Method::group8},
    {1024, 1024, 8192, Method::group32},
    {1537, 777, 997, Method::group32},
    {3072, 768, 1536, Method::group32},
    {4096, 64, 512, Method::global},
    {4096, 1024, 4096, Method::group32},
    {4096, 4096, 256, Method::group32},
    {8192, 512, 1024, Method::group32},
};

Method shape_plan(const Product& d) {
    double best = std::numeric_limits<double>::infinity();
    Method chosen = Method::global;
    for (const auto& shape : calibration) {
        const double m = std::log2(double(d.m) / shape.m);
        const double n = std::log2(double(d.n) / shape.n);
        const double k = std::log2(double(d.k) / shape.k);
        const double distance = m*m + n*n + k*k;
        if (distance < best) {
            best = distance;
            chosen = shape.method;
        }
    }
    return chosen;
}

struct Event {
    cudaEvent_t value{};
    Event() { cuda_check(cudaEventCreate(&value), "create timing event"); }
    ~Event() { cudaEventDestroy(value); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
};

// Keep the Python-facing policy order independent of optional benchmark enums.
Method dispatch(int id, const Product& d) {
    switch (id) {
        case 0: return Method::global;
        case 1: return Method::group8;
        case 2: return Method::group32;
        case 3: return Method::automatic;
        case 4: return Method::automatic_hist;
        case 5: return Method::automatic_hist32;
        case 6: return shape_plan(d);
        case 7: return Method::width_rule;
        case 8: return Method::automatic_short_dot;
        default: throw std::invalid_argument("unknown selector");
    }
}
} // namespace

EXPORT int selector_short_dot_cutoff() { return ozbench::short_dot_q_cutoff; }

EXPORT const char* selector_run(Product* d, int id, double* times, int* stats) {
    try {
        if (!engine) throw std::logic_error("freeze the reference first");
        Event start, end;
        const auto run = [&]() {
            engine->run(dispatch(id, *d), d->a.value, d->bt.value, d->result.value);
            cuda_check(cudaDeviceSynchronize(), "finish resident product");
        };
        const unsigned size = unsigned(d->m)*d->n;
        run();
        const auto warm_plan = engine->selected();
        cuda_check(cudaMemset(d->result.value, 0xff, sizeof(double)*size), "poison output");
        cuda_check(cudaDeviceSynchronize(), "finish poison");
        // Stream elapsed includes the host-planning gap. Do not add it to the
        // CPU interval or interpret it as the sum of kernel durations.
        cuda_check(cudaEventRecord(start.value), "start interval");
        const auto begin = std::chrono::steady_clock::now();
        run();
        const auto elapsed = std::chrono::steady_clock::now()-begin;
        cuda_check(cudaEventRecord(end.value), "end interval");
        cuda_check(cudaEventSynchronize(end.value), "finish interval");
        float stream_ms;
        cuda_check(cudaEventElapsedTime(&stream_ms, start.value, end.value), "stream time");
        times[0] = std::chrono::duration<double, std::milli>(elapsed).count();
        times[1] = engine->planning_us();
        times[2] = stream_ms;
        if (warm_plan != engine->selected())
            throw std::runtime_error("warm and timed plans disagree");
        cuda_check(cudaMemset(d->errors.value, 0, 2*sizeof(unsigned)), "clear counters");
        compare<<<(size+255ULL)/256,256>>>(d->result.value, d->reference.value, size,
                                          d->witnesses.value, d->count, d->errors.value);
        cuda_check(cudaGetLastError(), "check selected plan");
        unsigned errors[2];
        cuda_check(cudaMemcpy(errors, d->errors.value, sizeof(errors), cudaMemcpyDeviceToHost),
                   "read comparison");
        stats[0] = errors[0];
        stats[1] = errors[1];
        stats[2] = static_cast<int>(engine->selected());
        stats[3] = engine->batch_calls();
        stats[4] = engine->low_precision_products();
        stats[5] = engine->fallback_rectangles();
        stats[6] = engine->uniform_channels();
        return nullptr;
    } catch (const std::exception& e) {
        message = e.what();
        return message.c_str();
    }
}
