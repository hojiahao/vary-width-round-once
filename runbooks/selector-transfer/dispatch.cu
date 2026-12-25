// Keep the same workspace, joint planner and verification kernel for both arms.
#include "../matched/paired.cu"
#include <iomanip>
#include <sstream>

namespace {
std::unique_ptr<ozbench::detail::LtDispatch> tuner;
}

EXPORT int joint_policy() { return int(Method::automatic_joint); }

EXPORT const char* dispatch_mode(int enabled) {
    try {
        if (!engine) throw std::logic_error("run the uniform reference first");
        if (enabled && !tuner) tuner = std::make_unique<ozbench::detail::LtDispatch>();
        engine->set_dispatch(enabled ? tuner.get() : nullptr);
        return nullptr;
    } catch (const std::exception& e) {
        message = e.what();
        return message.c_str();
    }
}

EXPORT const char* freeze_dispatch() {
    tuner->freeze();
    std::ostringstream out;
    out << std::setprecision(9);
    for (const auto& [layout, plan] : tuner->plans()) {
        out << layout.m << ',' << layout.n << ',' << layout.k << ',' << layout.batch << ','
            << layout.stride_a << ',' << layout.stride_b << ',' << plan.rank << ','
            << plan.available << ',' << plan.tested << ',' << plan.reference_ms << ','
            << plan.best_ms << '\n';
    }
    message = out.str();
    return message.c_str();
}

EXPORT void dispatch_close(Product* data) {
    matched_close(data);
    tuner.reset();
}
