// Exactly one matched_open, Product, frozen reference and CUDA context.
#include "hybrid.cu"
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
