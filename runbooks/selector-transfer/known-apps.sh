#!/usr/bin/env bash
set -euo pipefail
study=$1
repo=$study/repo
raw=$study/results
export PYTHONPATH=$study/pydeps
export OZAKI_LIB=$study/build/libcertified.so
export OZAKI_TIME_MODEL=$study/calibration/model.txt
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p "$raw"/{dfmp2,bcsstk14}
cd "$raw/eigen"
python3 fetch.py
python3 -u experiment.py PPE354 --rounds 7 --time-selector
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -u "$repo/runbooks/selector-transfer/dfmp2.py" --lib "$OZAKI_LIB" --output "$raw/dfmp2"
python3 -u "$repo/runbooks/mixed-width/holdout.py" --lib "$OZAKI_LIB" --cert "$study/build/linear.so" --matrix "$raw/bcsstk14.mtx.gz" --output "$raw/bcsstk14" --time-selector --rounds 7
python3 -u experiment.py PPE3594 --rounds 7 --time-selector
