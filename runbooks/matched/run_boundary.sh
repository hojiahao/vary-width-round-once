#!/usr/bin/env bash
set -euo pipefail
driver_dir=$(cd "$(dirname "$0")" && pwd)
work=${1:?usage: bash run_boundary.sh FRESH_DIR LIBRARY CALIBRATION_CSV}
library=${2:?provide the nine-policy selector_trial.so}
calibration=${3:?provide calibration.csv}
mkdir "$work"
python3 -IB "$driver_dir/selector_boundary.py" generate "$work/inputs"
printf '%s  %s\n' 2893899025e6aae44ab9ae00288eccd8e5e479284dedb7bac2c688c5b63e2ad8 "$work/inputs/manifest.csv" | sha256sum -c -
python3 -IBu "$driver_dir/selector_trial.py" --short-dot --inputs "$work/inputs" \
    --manifest "$work/inputs/manifest.csv" --lib "$library" --rounds 11 --output "$work/trial"
python3 -IB "$driver_dir/selector_boundary.py" score "$work/trial" \
    --calibration "$calibration" | tee "$work/report.txt"
