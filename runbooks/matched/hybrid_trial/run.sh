#!/usr/bin/env bash
set -euo pipefail
work=$1
mkdir "$work"
python3 -IB hybrid_inputs.py "$work/inputs"
cmp manifest.csv "$work/inputs/manifest.csv"
python3 -IBu hybrid.py --lib hybrid.so --inputs "$work/inputs" \
  --manifest manifest.csv --rounds 11 --output "$work/trial"
