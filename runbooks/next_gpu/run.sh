#!/usr/bin/env bash
# This script runs at the root of a prepared bundle.
set -euo pipefail
cd "$(dirname -- "$0")"
profile=$(cat profile)
action=${1:-run}
selector=runbooks/selector-transfer
solver=runbooks/verified-solve/paired.py
multi=runbooks/multi-gpu
recheck=runbooks/next_gpu/recheck.py
export CUDA_PATH=${CUDA_PATH:-/usr/local/cuda}
export PATH="$CUDA_PATH/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
export JOBS=${JOBS:-4}
flags=(-std=c++17 -O3 -Iinclude -Isrc/cuda -I"$selector"
       -DOZAKI_ENABLE_ADAPTIVE_SELECTOR -DOZAKI_ENABLE_DIRECT_CRT=1
       -DOZAKI_GARNER_RECIPROCAL=1 -DOZAKI_TILED_WIDE=1
       -DOZAKI_ENABLE_MERGED_WIDE -DOZAKI_ENABLE_INTERVAL_FILTER
       -DOZAKI_ENABLE_VECTOR_PACK -DOZAKI_PACK_BARRETT=1 -DOZAKI_PACK_CHANNELS=4)

sha256sum --quiet --strict -c sources.sha256
case "$profile" in
    a100)
        python3 "$solver" --help >/dev/null
        python3 "$selector/product_gate.py" --help >/dev/null
        python3 - <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, "runbooks/verified-solve")
import paired
from paired import prepare
inputs = Path("solver-inputs")
prepare.verify(inputs / "cxsc-2-5-4.tar.gz", paired.build.ARCHIVE_HASH)
prepare.verify(inputs / "bcsstk10.tar.gz", prepare.SOURCE_HASH)
prepare.verify(inputs / "bcsstk24.mtx.gz", paired.LARGE_HASH)
sys.path.insert(0, "peers/hybrid_peers")
import audit
audit.check_suite(audit.read(Path("peers/manifest.csv")))
PY
        ;;
    b300) python3 "$selector/dispatch.py" --help >/dev/null ;;
    dual)
        bash -n "$multi/run.sh"
        if [[ -f "$recheck" ]]; then python3 "$recheck" --help >/dev/null; fi
        ;;
    *) echo "unknown bundle" >&2; exit 2 ;;
esac
echo "Verified $profile sources and manifests"

audit() {
    case "$profile" in
        a100)
            for task in peers solve gate panels; do
                case "$task" in
                    peers|panels) file="results/$task/calibration/model.txt" ;;
                    *) file="results/$task/model.txt" ;;
                esac
                cmp results/calibration/model.txt "$file"
            done
            python3 -IB peers/hybrid_peers/audit.py results/peers/trial
            python3 "$selector/product_gate.py" check results/gate
            python3 "$solver" check results/solve
            python3 "$multi/summarize.py" results/panels
            grep -F 'GPU product vs CPU reference: 8000 entries' results/views.txt
            ;;
        b300)
            cmp results/calibration/model.txt results/dispatch/model.txt
            python3 "$selector/dispatch.py" check results/dispatch ;;
        dual)
            for n in 65 16384 32768; do test -s "results/scaling/$n/memory.csv"; done
            python3 "$multi/summarize.py" results/scaling
            if [[ -e results/paired ]]; then
                python3 "$recheck" audit
            fi
            ;;
    esac
}

case "$action" in
    check) exit ;;
    paired)
        if [[ "$profile" != dual || ! -f "$recheck" ]]; then
            echo "Use the dual bundle prepared with --assets." >&2
            exit 2
        fi
        ;;
    audit)
        (cd results && sha256sum --quiet --strict -c SHA256SUMS)
        audit
        exit ;;
    run) ;;
    *) echo "Usage: bash run.sh [check|run|paired|audit]" >&2; exit 2 ;;
esac

if [[ -e results/SHA256SUMS ]]; then
    echo "Results already sealed. Use bash run.sh audit or extract a new bundle."
    exit 1
fi
for tool in nvcc nvidia-smi g++ make; do command -v "$tool"; done
if [[ "$profile" == a100 ]]; then
    for tool in cmake patch taskset lscpu; do command -v "$tool"; done
fi
python3 - "$action" <<'PY'
from pathlib import Path
import shutil
import sys
import numpy
import scipy.optimize
import tarfile
profile = Path("profile").read_text().strip()
print("NumPy", numpy.__version__, "SciPy", scipy.__version__)
if profile == "a100" and not hasattr(tarfile, "data_filter"):
    raise SystemExit("requires Python tarfile.data_filter")
if profile == "a100":
    import sys
    sys.path.insert(0, "runbooks/verified-solve")
    from paired import topology
    cores, quota = topology()
    print("Physical CPU cores", len(cores), "CPU quota", quota)
    if len(cores) < 2 or (quota is not None and quota < 2):
        raise SystemExit("the paired CPU control requires multiple cores")
if sys.argv[1] == "paired":
    if not hasattr(tarfile, "data_filter") or sys.version_info < (3, 11):
        raise SystemExit("paired run requires Python 3.11+ with tarfile.data_filter")
    if not Path("build/sc27-a100/peers/inputs").exists() and shutil.disk_usage(".").free < 8 * 2**30:
        raise SystemExit("need 8 GiB free for the 212 inputs and builds")
elif not Path("build").exists():
    required = {"a100": 8, "b300": 4, "dual": 1}[profile]
    if shutil.disk_usage(".").free < required * 2**30:
        raise SystemExit(f"need {required} GiB free for inputs and builds")
PY
g++ -std=c++17 -x c++ -E -include boost/multiprecision/cpp_int.hpp /dev/null >/dev/null
mkdir -p build results
{
    nvidia-smi --query-gpu=name,uuid,driver_version --format=csv
    nvcc --version
    g++ --version
    python3 --version
    python3 -c 'import numpy, scipy; print(numpy.__version__, scipy.__version__)'
    sha256sum sources.sha256
    echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-unset}"
} > build/identity.txt
if [[ -f results/identity.txt ]]; then
    cmp results/identity.txt build/identity.txt
    cmp results/sources.sha256 sources.sha256
else
    cp build/identity.txt sources.sha256 results/
    nvidia-smi > results/before.txt
fi
cat results/identity.txt
export OZAKI_TIME_MODEL="$PWD/results/calibration/model.txt"

# All cold builds and input generation finish before any timed GPU work begins.
build_solve() {
    python3 "$solver" build solver-inputs build/solver --jobs "$JOBS" --sm 80
    python3 "$selector/product_gate.py" build build/gate.so --sm 80
    g++ -std=c++17 -O2 -Iinclude -c src/matmul.cpp -o build/matmul.o
    nvcc "${flags[@]}" -arch=sm_80 tests/test_gpu_product.cu build/matmul.o -lcublas -o build/views
}

build_panels() {
    g++ -std=c++17 -O2 -Iinclude -c "$multi/problem.cpp" -o build/problem.o
    nvcc "${flags[@]}" -arch=native -Xcompiler -fopenmp "$multi/panels.cu" build/problem.o -lcublas -o build/panels
}

build_planner() {
    local arm=$1
    local include=()
    if [[ "$arm" == original ]]; then include=(-Ibuild/original); fi
    nvcc "${include[@]}" "${flags[@]}" -arch=sm_80 --cudart shared --shared \
        -Xcompiler=-fPIC,-fvisibility=hidden,-fvisibility-inlines-hidden,-fno-gnu-unique \
        -Xlinker=-Bsymbolic "$selector/product_gate.cu" -lcublas -o "build/$arm.so"
}

build_scaling() {
    g++ -std=c++17 -O2 -Iinclude -c "$multi/problem.cpp" -o build/problem.o
    nvcc "${flags[@]}" -arch=native -Xcompiler -fopenmp "$multi/study.cu" build/problem.o -lcublas -o build/study
}

generate_b300() {
    g++ -std=c++17 -O2 -Iinclude benchmarks/generate_rect.cpp -o build/generate
    python3 - <<'PY'
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import sys
sys.path.insert(0, "runbooks/matched")
from run_matched import prepare_one, read_manifest
dest = Path("build/inputs")
dest.mkdir(exist_ok=True)
with ThreadPoolExecutor(max_workers=int(os.environ["JOBS"])) as pool:
    list(pool.map(lambda case: prepare_one(case, dest, Path("build/generate")), read_manifest()))
print("51 input hashes verified")
PY
}

# Save each build log even if another worker fails.
workers=()
spawn() {
    local label=$1
    shift
    echo "Starting $label"
    "$@" > "results/$label.log" 2>&1 &
    workers+=("$!")
}
join_workers() {
    local failed=0
    for pid in "${workers[@]}"; do
        wait "$pid" || failed=1
    done
    if ((failed)); then
        tail -n 25 results/*.log >&2
        exit 1
    fi
}
calibrate() {
    if [[ ! -s "$OZAKI_TIME_MODEL" ]]; then
        mkdir -p results/calibration
        "$1" > results/calibration/stages.csv
        python3 "$selector/fit_profile.py" results/calibration
    fi
}

case "$profile" in
    a100)
        grep -q A100 results/identity.txt
        export PEER212_SCRATCH="$PWD/peers"
        if [[ ! -d peers/inputs ]]; then
            spawn inputs python3 -u peers/hybrid_peers/inputs_212.py
        fi
        if [[ ! -f peers/binaries.sha256 ]]; then
            spawn build-peers bash peers/launch.sh build
        fi
        if [[ ! -x build/views ]]; then spawn build-solve build_solve; fi
        if [[ ! -x build/panels ]]; then spawn build-panels build_panels; fi
        join_workers
        calibrate peers/profile
        build/views | tee results/views.txt
        if [[ ! -d results/peers ]]; then
            bash peers/launch.sh run
            mv peers/results results/peers
        fi
        if [[ ! -e results/gate/summary.csv ]]; then
            python3 -u "$selector/product_gate.py" run peers/inputs "$OZAKI_TIME_MODEL" results/gate \
                --lib build/gate.so | tee results/gate.log
        fi
        python3 -u "$solver" run build/solver results/solve --model "$OZAKI_TIME_MODEL" --rounds 4
        if [[ ! -s results/panels/summary.csv ]]; then
            SC27_PANEL_EXECUTABLE="$PWD/build/panels" SC27_PANEL_CALIBRATION="$PWD/results/calibration" \
                bash "$multi/panels.sh" results/panels
        fi
        ;;
    b300)
        grep -q B300 results/identity.txt
        spawn inputs generate_b300
        spawn build-lt nvcc "${flags[@]}" -arch=sm_103 -DOZAKI_ENABLE_LT_DISPATCH \
            --shared -Xcompiler=-fPIC "$selector/dispatch.cu" -lcublas -lcublasLt -o build/dispatch.so
        spawn build-profile nvcc "${flags[@]}" -arch=sm_103 "$selector/profile.cu" -lcublas -o build/profile
        join_workers
        calibrate build/profile
        python3 -u "$selector/dispatch.py" run build/inputs "$OZAKI_TIME_MODEL" build/dispatch.so \
            results/dispatch | tee results/dispatch.log
        ;;
    dual)
        if [[ "$action" == paired ]]; then
            grep -q A100 results/identity.txt
            python3 "$recheck" prepare
            touch results/paired
            if [[ ! -d build/sc27-a100/peers/inputs ]]; then
                spawn inputs python3 -u build/sc27-a100/peers/hybrid_peers/inputs_212.py
            fi
            spawn build-original build_planner original
            spawn build-repaired build_planner repaired
            spawn build-scaling build_scaling
            spawn build-profile nvcc "${flags[@]}" -arch=native "$selector/profile.cu" -lcublas -o build/profile
            join_workers
            export SC27_SCALING_BUILD="$PWD/build"
        fi
        if [[ ! -s results/scaling/summary.csv ]]; then
            if [[ -d results/scaling ]]; then
                previous=$(mktemp -d results/scaling-partial.XXXXXXXX)
                mv results/scaling "$previous/"
            fi
            bash "$multi/run.sh" results/scaling
        fi
        if [[ "$action" == paired && ! -s results/recheck/summary.csv ]]; then
            if [[ -d results/recheck ]]; then
                previous=$(mktemp -d results/recheck-partial.XXXXXXXX)
                mv results/recheck "$previous/"
                if [[ -f results/recheck.log ]]; then mv results/recheck.log "$previous/"; fi
            fi
            python3 -u "$recheck" run | tee results/recheck.log
        fi
        ;;
esac
nvidia-smi > results/after.txt
audit | tee results/audit.log
(
    cd results
    find . -type f ! -path ./SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > ../build/checksums
    mv ../build/checksums SHA256SUMS
    sha256sum --quiet --strict -c SHA256SUMS
)
archive="sc27-$profile-results.tar.gz"
tar czf "$archive" results
sha256sum "$archive" > "$archive.sha256"
echo "Verified. Copy $archive and $archive.sha256 back before releasing this instance."
