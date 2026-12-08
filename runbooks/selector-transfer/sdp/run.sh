#!/usr/bin/env bash
# Supply the experiment root and Python binary on other machines.
set -euo pipefail
study_dir=${1:?study root}
py_bin=${2:-python3}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export OZAKI_TIME_MODEL="$study_dir/calibration/model.txt"
export PYTHONPATH="$study_dir/pydeps${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
for case_name in mcp100 mcp250-1; do
    "$py_bin" "$study_dir/repo/runbooks/selector-transfer/sdp/experiment.py" \
        --data "$study_dir/sdp-external/sdplib" --case "$case_name" \
        --csdp "$study_dir/sdp-external/csdp-source/solver/csdp" \
        --certificate "$study_dir/build/libsdp-cert.so" --lib "$study_dir/build/libcertified.so" \
        --output "$study_dir/results/sdp/$case_name"
done
