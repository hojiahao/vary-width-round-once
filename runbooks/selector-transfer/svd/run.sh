#!/usr/bin/env bash
set -eu
study=${1:-/data/coding/ozaki-study-30604}
threads=${2:-4}
script_dir=$(cd -- "$(dirname -- "$0")" && pwd)
export PYTHONPATH="$study/pydeps${PYTHONPATH:+:$PYTHONPATH}"
export OZAKI_TIME_MODEL="$study/calibration/model.txt"
export OPENBLAS_NUM_THREADS=$threads OMP_NUM_THREADS=$threads MKL_NUM_THREADS=$threads
test -s "$OZAKI_TIME_MODEL"
exec python3 "$script_dir/experiment.py" --data "$study/results/svd/inputs" --out "$study/results/svd" --lib "$study/build/libcertified.so" --cert "$study/build/svd-certificate.so" --threads "$threads"
