#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
cd "$here"
sha256sum --quiet -c SHA256SUMS
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
compiler=${CXX:-c++}
flags=(-std=c++17 -O2 -ffp-contract=off -Iinclude)
"$compiler" "${flags[@]}" tests/test_exact.cpp -lmpfr -lgmp -o "$tmp/exact"
"$compiler" "${flags[@]}" tests/test_residue.cpp -o "$tmp/residue"
"$compiler" "${flags[@]}" src/matmul.cpp tests/test_matmul.cpp -o "$tmp/matmul"
"$tmp/exact"
"$tmp/residue"
"$tmp/matmul"
evidence=runbooks/eigenspectrum/results/nearsum-a100
mkdir "$tmp/evidence"
cp -R "$evidence/run" "$evidence/analysis" "$tmp/evidence/"
python3 "$tmp/evidence/analysis/verify_and_summarize.py" > "$tmp/summary.log"
cmp "$tmp/evidence/analysis/verified-summary.json" "$evidence/analysis/verified-summary.json"
cmp "$tmp/evidence/analysis/seconds-saved-per-round.csv" "$evidence/analysis/seconds-saved-per-round.csv"
python3 reproduction/application/verified/summarize.py experiments/results/verified/final-*.csv
python3 - <<'PY'
import csv, glob
for path in sorted(glob.glob('experiments/results/verified/final-*.csv')):
    with open(path) as stream:
        rows = list(csv.DictReader(stream))
    assert rows and all(int(r['public_return_code']) == int(r['solution_endpoint_differences']) == 0 for r in rows), path
print("The structural and covariance solve records agree on every reported endpoint.")
PY
table_args=()
if [[ -n "${SC27_SECTIONS:-}" ]]; then
    table_args=(--tex "$SC27_SECTIONS/applications.tex")
fi
python3 runbooks/eigenspectrum/check_sc_table7.py "${table_args[@]}"

(cd runbooks/eigenspectrum/nearsum && sha256sum --quiet -c SHA256SUMS)
fresh=runbooks/eigenspectrum/results/artifact-reproduction-a100
mkdir -p "$tmp/fresh/analysis"
cp -R "$fresh/run" "$tmp/fresh/"
cp "$evidence/analysis/verify_and_summarize.py" "$tmp/fresh/analysis/"
python3 "$tmp/fresh/analysis/verify_and_summarize.py" > "$tmp/fresh-summary.log"
cmp "$tmp/fresh/analysis/verified-summary.json" "$fresh/analysis/verified-summary.json"
cmp "$tmp/fresh/analysis/seconds-saved-per-round.csv" "$fresh/analysis/seconds-saved-per-round.csv"
python3 runbooks/matched/run_matched.py summarize "$fresh/a2/rect-v1.csv" "$fresh/a2/rect-v2.csv" "$fresh/a2/rect-shape-test.csv" --output "$tmp/matched"
cmp "$tmp/matched/family-totals.csv" "$fresh/a2/family-totals.csv"
python3 reproduction/correctness/make_rounding_inputs.py "$tmp/edges" > "$tmp/coverage.csv"
(cd "$tmp/edges" && sha256sum --quiet -c "$here/$fresh/a1/inputs.sha256")
echo 'Fresh A100 application timings, 2,244 A2 calls and both regenerated A1 input hashes agree.'

# Reconstruct all ten inputs from the five-policy logs, without a manuscript.
study=runbooks/selector-transfer
data=$study/results/a100
python3 "$study/paired_analysis.py" "$data/raw" "$tmp/analysis"
python3 "$study/paired_analysis.py" "$data/raw" "$tmp/analysis-extension" \
    --extension BCSSTK13 --extension Methane-DFMP2
for panel in analysis analysis-extension; do
    for summary in paired-program-savings.csv policy-medians.csv; do
        cmp "$tmp/$panel/$summary" "$data/$panel/$summary"
    done
done
echo 'All ten application summaries agree with the five-policy raw logs.'

if [[ -n "${SC27_SECTIONS:-}" ]]; then
    python3 - "$tmp/table-selector-transfer.tex" <<'PYTABLE'
from pathlib import Path
import sys
study = Path("runbooks/selector-transfer")
sys.path.insert(0, str(study))
from manuscript_display import measurements, table
table(measurements(study / "results/a100/raw"), Path(sys.argv[1]))
PYTABLE
    cmp "$tmp/table-selector-transfer.tex" "$SC27_SECTIONS/table-selector-transfer.tex"
    echo 'All ten rows match the supplied table.'
fi
