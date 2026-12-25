// Keep the historical probe byte-identical. This optional build enables
// adaptive exact planning in the same process as its guarded q20 sibling.
#include "../matched/truncation/trunc.cu"

EXPORT int adaptive_policy_id() {
    return static_cast<int>(ozbench::Method::automatic_dp);
}
