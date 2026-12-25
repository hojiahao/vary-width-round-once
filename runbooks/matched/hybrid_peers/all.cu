// Exactly one matched_open, Product, frozen reference and CUDA context.
#include "hybrid.cu"
#ifdef OZAKI_ENABLE_ADAPTIVE_SELECTOR
// Query the value compiled into this DSO. Enabling the legacy layout arm
// changes the enum numbering compared with the stand-alone benchmark.
EXPORT int joint_policy() {
    return static_cast<int>(Method::automatic_joint);
}
#endif
namespace {
struct Event {
    cudaEvent_t value{};
    Event() { cuda_check(cudaEventCreate(&value), "create timing event"); }
    ~Event() { cudaEventDestroy(value); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
};
}
#include "peer.inc"
#include "vendor.inc"
