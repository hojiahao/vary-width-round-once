#!/usr/bin/env bash
# Run inside the staged A100 bundle. All timed methods share one CUDA context.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
cd "$here"
action=${1:-all}
cuda=${CUDA_PATH:-/usr/local/cuda}
export CUDA_PATH="$cuda" PATH="$cuda/bin:$PATH"
export OPENBLAS_NUM_THREADS=1
jobs=${JOBS:-4}
scratch=${PEER212_SCRATCH:-$here}
mkdir -p "$scratch"
scratch=$(cd "$scratch" && pwd)
sha256sum --quiet --strict -c sources.sha256

build() {
    (
        cd peerpack
        sha256sum --quiet --strict -c upstream.sha256
        mkdir -p gem
        tar xf GEMMul8-3.5.7.tar.gz --strip-components=1 -C gem
        make -C gem -j"$jobs" lib/libgemmul8.a BACKEND=cuda CUDA_PATH="$cuda" \
            GPU_ARCH=80 OPS=gemm OZ2_BACKENDS=INT8 GEMM_TYPE_TRIPLES_REAL=d_d_d \
            GEMM_TYPE_TRIPLES_COMPLEX= GEMMLT_BACKEND_CODES= CORE_TYPES=double \
            CORE_UNDO_TRIPLES=double_double_double
        oz=ozblas-1.5a02
        tar xf "$oz.tgz"
        patch --batch -d "$oz" -p1 < final-block-stride.patch
        make -C "$oz/src/cuda" -j"$jobs" blas CUDA_PATH="$cuda" INC_PATH=../../include \
            NVCCFLAGS="-O3 --expt-relaxed-constexpr -arch=sm_80 -Xcompiler=-fPIC" \
            FLAGS="-O3 -fPIC -I../../include" CG=no CSRMV=no GEMV=no AXPY=no DOT=no NRM2=no
    )
    bash hybrid_peers/build.sh --auto-joint
    nvcc -std=c++17 -O3 -arch=sm_80 -Icombo -DOZAKI_ENABLE_ADAPTIVE_SELECTOR \
         -DOZAKI_ENABLE_DIRECT_CRT=1 -DOZAKI_GARNER_RECIPROCAL=1 -DOZAKI_TILED_WIDE=1 \
         -DOZAKI_ENABLE_MERGED_WIDE -DOZAKI_ENABLE_INTERVAL_FILTER -DOZAKI_ENABLE_VECTOR_PACK \
         -DOZAKI_PACK_BARRETT=1 -DOZAKI_PACK_CHANNELS=4 combo/profile.cu -lcublas -o profile
    sha256sum profile hybrid_peers/all.so > binaries.sha256
}

audit() {
    python3 -IB hybrid_peers/audit.py results/trial | tee results/audit.txt
    (cd results && sha256sum calibration/* trial/* *.txt *.log *.sha256 > SHA256SUMS)
}

case "$action" in
    check) python3 -Bu hybrid_peers/inputs_212.py --scratch "$scratch" --check; exit ;;
    audit) audit; exit ;;
    build) build 2>&1 | tee build.log; exit ;;
    all|run) ;;
    *) echo "Usage: bash launch.sh [check|build|run|audit|all]" >&2; exit 2 ;;
esac

if [[ -e results ]]; then
    echo "Existing results found. Preserve them and use a fresh bundle for a new trial." >&2
    exit 1
fi
if [[ ! -d "$scratch/inputs" ]]; then
    python3 -Bu hybrid_peers/inputs_212.py --scratch "$scratch" > inputs.log 2>&1 &
    generator=$!
    trap 'wait "$generator" || tail -30 inputs.log' EXIT
fi
if [[ ! -e binaries.sha256 ]]; then
    build 2>&1 | tee build.log
fi
sha256sum --strict -c binaries.sha256
if [[ -n ${generator:-} ]]; then
    trap - EXIT
    wait "$generator" || { tail -30 inputs.log; exit 1; }
fi
mkdir -p results/calibration
cp sources.sha256 binaries.sha256 build.log results/
if [[ -e inputs.log ]]; then cp inputs.log results/; fi
{
    nvidia-smi
    nvcc --version
    g++ --version
    python3 --version
} > results/device.txt
if [[ -n ${OZAKI_TIME_MODEL:-} ]]; then
    cp "$OZAKI_TIME_MODEL" results/calibration/model.txt
    echo 'Reused externally supplied model' >results/model-source.txt
else
    ./profile > results/calibration/stages.csv
    python3 -B combo/fit_profile.py results/calibration
    echo 'Fitted locally from 845 observations' >results/model-source.txt
fi
export OZAKI_TIME_MODEL="$here/results/calibration/model.txt"
python3 -IBu hybrid_peers/run.py --inputs "$scratch/inputs" --manifest manifest.csv \
    --auto-joint --rounds 11 --output results/trial 2>&1 | tee results/measurement.log
audit
