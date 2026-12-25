#!/usr/bin/env bash
# From the experiment root containing combo/, peerpack/ and vendorpack/.
set -euo pipefail
bundle=$(dirname "$0")
cuda=${CUDA_PATH:-/usr/local/cuda}
gem=peerpack/gem
oz=peerpack/ozblas-1.5a02
test -f "$gem/lib/libgemmul8.a"
test -f "$oz/lib/libcuozblas.a"
test -f combo/hybrid.cu
# Preserve the frozen wrappers and strip only the two old selector includes.
for arm in peer vendor; do
    file="$arm"pack/"$arm".cu
    test "$(grep -Fc '#include "selector_trial.cu"' "$file")" -eq 1
    sed '/^#include "selector_trial.cu"$/d' "$file" > "$bundle/$arm.inc"
done
"$cuda/bin/nvcc" -std=c++17 -O3 -arch=sm_80 --cudart shared --shared \
    -Xcompiler=-fPIC,-fno-gnu-unique -Xlinker=-Bsymbolic -Xlinker=-z -Xlinker=defs \
    -Icombo -Ipeerpack -I"$gem/include" -I"$oz/include" -DPEER_NEARSUM \
    -DOZAKI_PACK_CHANNELS=4 -DOZAKI_PACK_BARRETT=1 -DOZAKI_ENABLE_INTERVAL_FILTER \
    -DOZAKI_ENABLE_MERGED_WIDE -DOZAKI_ENABLE_VECTOR_PACK -DOZAKI_ENABLE_WIDE_BUCKETS \
    -DOZAKI_ENABLE_DIRECT_CRT=1 -DOZAKI_ENABLE_HISTOGRAM_SELECTOR -DOZAKI_ENABLE_PLANNER_TIMING \
    "$bundle/all.cu" "$gem/lib/libgemmul8.a" -lcublas -lcublasLt \
    "$oz/lib/libcuozblas.a" -lcusparse -lcublas -ldl -o "$bundle/all.so"
sha256sum "$bundle/all.so"
