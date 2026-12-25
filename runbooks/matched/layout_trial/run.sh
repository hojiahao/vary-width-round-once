#!/usr/bin/env bash
set -euo pipefail
work=$1
mkdir "$work"
nvcc -std=c++17 -O3 -arch=sm_80 -I. -DOZAKI_PACK_CHANNELS=4 -DOZAKI_PACK_BARRETT=1 \
  -DOZAKI_ENABLE_INTERVAL_FILTER -DOZAKI_ENABLE_MERGED_WIDE -DOZAKI_ENABLE_VECTOR_PACK \
  -DOZAKI_ENABLE_WIDE_BUCKETS -DOZAKI_ENABLE_DIRECT_CRT=1 -DOZAKI_ENABLE_HISTOGRAM_SELECTOR \
  -DOZAKI_ENABLE_PLANNER_TIMING --cudart shared --shared -Xcompiler=-fPIC,-fno-gnu-unique \
  -Xlinker=-Bsymbolic selector_trial.cu -lcublas -o "$work/layout.so"
python3 -IB layout_inputs.py generate "$work/inputs"
cmp manifest.csv "$work/inputs/manifest.csv"
python3 -IBu selector_trial.py --short-dot --inputs "$work/inputs" --manifest "$work/inputs/manifest.csv" \
  --lib "$work/layout.so" --rounds 11 --output "$work/trial"
python3 -IB layout_inputs.py score "$work/trial" --calibration calibration.csv | tee "$work/report.txt"
