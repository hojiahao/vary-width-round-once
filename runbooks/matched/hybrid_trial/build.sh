#!/usr/bin/env bash
set -euo pipefail
nvcc -std=c++17 -O3 -arch=sm_80 -I. -DOZAKI_PACK_CHANNELS=4 -DOZAKI_PACK_BARRETT=1 \
  -DOZAKI_ENABLE_INTERVAL_FILTER -DOZAKI_ENABLE_MERGED_WIDE -DOZAKI_ENABLE_VECTOR_PACK \
  -DOZAKI_ENABLE_WIDE_BUCKETS -DOZAKI_ENABLE_DIRECT_CRT=1 -DOZAKI_ENABLE_HISTOGRAM_SELECTOR \
  -DOZAKI_ENABLE_PLANNER_TIMING --cudart shared --shared -Xcompiler=-fPIC,-fno-gnu-unique \
  -Xlinker=-Bsymbolic hybrid.cu -lcublas -o hybrid.so
