#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo "usage: bash runbooks/multi-gpu/run.sh RESULTS_DIR [--cpu-check|--smoke]" >&2
    exit 2
fi
mode=${2:---full}
case "$mode" in
    --full|--smoke|--cpu-check|--panels) ;;
    *) echo "unknown mode $mode" >&2; exit 2 ;;
esac

here=$(cd -- "$(dirname -- "$0")" && pwd)
results=$(realpath -m -- "$1")
mkdir -p -- "$results"
if [[ -n $(find "$results" -mindepth 1 -print -quit) ]]; then
    echo "results directory must be empty" >&2
    exit 2
fi
mkdir "$results/build-log"
build=$(mktemp -d)
trap 'rm -rf -- "$build"' EXIT
cd "$here/../.."
echo "$mode" > "$results/mode.txt"
sha256sum runbooks/multi-gpu/*.{cpp,hpp,cu,csv,sh,py} include/exact.hpp \
    src/cuda/*.{cuh,hpp} runbooks/selector-transfer/{profile.cu,planner_dp.hpp,planner_time.cuh,fit_profile.py} \
    > "$results/source.sha256"
g++ --version > "$results/build-log/gcc.txt"

if [[ $mode == --cpu-check ]]; then
    g++ -std=c++17 -O2 -Iinclude -DOZAKI_TEST_STRIPES "$here/problem.cpp" -o "$build/check"
    cd "$results"
    "$build/check" "$(awk -F, '$1==65 {print $4}' "$here/cases.csv")" | tee checks.txt
    exit 0
fi

python3 - "$mode" <<'PY'
import sys
from pathlib import Path
import numpy
import scipy.optimize

available = next(int(line.split()[1]) * 1024 for line in Path('/proc/meminfo').read_text().splitlines()
                 if line.startswith('MemAvailable:'))
for base, limit, used in [('/sys/fs/cgroup', 'memory.max', 'memory.current'),
                          ('/sys/fs/cgroup/memory', 'memory.limit_in_bytes', 'memory.usage_in_bytes')]:
    path = Path(base) / limit
    if path.exists() and path.read_text().strip() != 'max':
        available = min(available, int(path.read_text()) - int((Path(base) / used).read_text()))
needed = 1 if sys.argv[1] == '--smoke' else 36
if available < needed * 2**30:
    raise SystemExit(f"need {needed} GiB of available host memory including cgroup headroom")
PY

nvidia-smi > "$results/before.txt"
nvidia-smi topo -m > "$results/topology.txt" || echo 'topology unavailable' >> "$results/topology.txt"
nvcc --version > "$results/build-log/nvcc.txt"
flags=(-std=c++17 -O3 -arch=native -Iinclude -Isrc/cuda -Irunbooks/selector-transfer
       -DOZAKI_ENABLE_ADAPTIVE_SELECTOR -DOZAKI_ENABLE_DIRECT_CRT=1
       -DOZAKI_GARNER_RECIPROCAL=1 -DOZAKI_TILED_WIDE=1
       -DOZAKI_ENABLE_MERGED_WIDE -DOZAKI_ENABLE_INTERVAL_FILTER
       -DOZAKI_ENABLE_VECTOR_PACK -DOZAKI_PACK_BARRETT=1 -DOZAKI_PACK_CHANNELS=4)
printf '%s\n' "${flags[@]}" > "$results/build-log/flags.txt"
if [[ $mode == --panels && -n ${SC27_PANEL_EXECUTABLE:-} ]]; then
    cp "$SC27_PANEL_EXECUTABLE" "$build/study"
elif [[ $mode == --full && -n ${SC27_SCALING_BUILD:-} ]]; then
    cp "$SC27_SCALING_BUILD/study" "$build/study"
else
    g++ -std=c++17 -O2 -Iinclude -c "$here/problem.cpp" -o "$build/problem.o"
    source_file=study.cu
    if [[ $mode == --panels ]]; then source_file=panels.cu; fi
    nvcc "${flags[@]}" -Xcompiler -fopenmp "$here/$source_file" "$build/problem.o" -lcublas -o "$build/study"
fi
sha256sum "$build/study" > "$results/build-log/binary.sha256"
max_order=32768
if [[ $mode == --smoke ]]; then max_order=65; fi
"$build/study" "$max_order" > "$results/preflight.csv"
mkdir "$results/calibration"
if [[ $mode == --panels && -n ${SC27_PANEL_CALIBRATION:-} ]]; then
    cp "$SC27_PANEL_CALIBRATION"/{model.txt,stages.csv,fit-check.csv} "$results/calibration/"
else
    if [[ $mode == --full && -n ${SC27_SCALING_BUILD:-} ]]; then
        cp "$SC27_SCALING_BUILD/profile" "$build/profile"
    else
        nvcc "${flags[@]}" runbooks/selector-transfer/profile.cu -lcublas -o "$build/profile"
    fi
    sha256sum "$build/profile" > "$results/build-log/profile.sha256"
    "$build/profile" > "$results/calibration/stages.csv"
    python3 runbooks/selector-transfer/fit_profile.py "$results/calibration"
fi
export OZAKI_TIME_MODEL="$results/calibration/model.txt"
while IFS=, read -r n seed reps digest; do
    if [[ $n == n ]]; then continue; fi
    if [[ $mode == --smoke && $n != 65 ]]; then continue; fi
    if [[ $mode == --full && $n == 8192 ]]; then continue; fi
    mkdir "$results/$n"
    (
        cd "$results/$n"
        "$build/study" "$n" "$seed" "$reps" "$digest" > devices.csv 2> >(tee progress.log >&2)
    )
done < "$here/cases.csv"
nvidia-smi > "$results/after.txt"
python3 "$here/summarize.py" "$results" | tee "$results/summary.csv"
