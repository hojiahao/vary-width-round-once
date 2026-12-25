#pragma once

namespace ozbench {

// Candidate calibrated on the synthetic 2026-12-23 A100 archive.
constexpr int short_dot_q_cutoff = 25;

// Apply after scoring the three plans, before materializing the selected IDs.
// For products below the histogram size gate, pass Plan::global. The caller
// supplies q from the usual uniform bound and a fitted cutoff (0 disables it).
// No channel count or arithmetic certificate is changed by this choice.
template <typename Plan>
constexpr Plan short_dot_plan(Plan histogram32, int k, int uniform_q, int cutoff) {
    if (histogram32 == Plan::global && k > 0 && k <= 256 &&
        cutoff > 0 && uniform_q >= cutoff)
        return Plan::group32;
    return histogram32;
}

}  // namespace ozbench
