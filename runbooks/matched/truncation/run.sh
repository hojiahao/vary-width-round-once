#!/usr/bin/env bash
# Run from sc/ after copying this directory to sc/truncgpu.
set -euo pipefail
probe=$(dirname "$0")
nvcc -std=c++17 -O3 -arch=sm_80 --cudart shared --shared \
    -Xcompiler=-fPIC,-fno-gnu-unique -Xlinker=-Bsymbolic -Xlinker=-z -Xlinker=defs \
    -Isrc/cuda -Irunbooks/matched \
    -DOZAKI_PACK_CHANNELS=4 -DOZAKI_PACK_BARRETT=1 -DOZAKI_ENABLE_INTERVAL_FILTER \
    -DOZAKI_ENABLE_MERGED_WIDE -DOZAKI_ENABLE_VECTOR_PACK -DOZAKI_ENABLE_WIDE_BUCKETS \
    -DOZAKI_ENABLE_DIRECT_CRT=1 -DOZAKI_ENABLE_HISTOGRAM_SELECTOR -DOZAKI_ENABLE_PLANNER_TIMING \
    "$probe/trunc.cu" -lcublas -o "$probe/trunc.so"
python3 -IBu "$probe/run.py" "$@"
