// Use the matched benchmark's allocation, warm-up, synchronization and full
// bitwise comparison. One engine and one immutable upload per input.
#include "../matched/paired.cu"

EXPORT int product_policy(int local) {
    return int(local ? Method::automatic_repair : Method::automatic_joint);
}

EXPORT void product_counts(unsigned* truncated, unsigned* repaired) {
    *truncated = engine->truncated_rectangles();
    *repaired = engine->repaired_outputs();
}
