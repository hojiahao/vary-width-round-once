#!/usr/bin/env bash
# Run from an extracted review artifact or a source checkout.
set -euo pipefail
if [[ $# != 2 || ! $1 =~ ^(a1|a2|a3|cxsc)$ ]]; then
  echo "usage: bash run-gpu.sh {a1|a2|a3|cxsc} NEW_OUTPUT_DIRECTORY" >&2
  exit 2
fi
mode=$1
mkdir -- "$2"
out=$(cd -- "$2" && pwd)
here=$(cd -- "$(dirname -- "$0")" && pwd)
if [[ -d "$here/benchmarks" ]]; then cd "$here"; else cd "$here/../.."; fi
root=$PWD
export CUDA_PATH=${CUDA_PATH:-/usr/local/cuda} CUDA_ARCH=${CUDA_ARCH:-sm_80}
nvcc="$CUDA_PATH/bin/nvcc"
cxx=${CXX:-c++}
case "$mode" in
  a1|a2)
    "$nvcc" -std=c++17 -O3 "-arch=$CUDA_ARCH" -Isrc/cuda benchmarks/gpu_bench.cu -lcublas -o "$out/gpu_bench"
    if [[ $mode == a1 ]]; then
      python3 reproduction/correctness/make_rounding_inputs.py "$out/edges" > "$out/coverage.csv"
      (cd "$out/edges" && sha256sum -c "$root/runbooks/eigenspectrum/results/artifact-reproduction-a100/a1/inputs.sha256")
      files=("$out"/edges/allcr*.bin)
      "$out/gpu_bench" 1 "$out/edges.csv" --methods=global,group8,auto --paired-warmup "${files[@]}"
      "$out/gpu_bench" 1 "$out/panels.csv" --methods=global,group8,auto --paired-warmup --panel-size=128 "${files[@]}"
      python3 - "$out/edges.csv" "$out/panels.csv" <<'PY'
import csv, sys
for path in sys.argv[1:]:
    with open(path) as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 6 and {r['method'] for r in rows} == {'global','group8','auto'}
    assert all(int(r['checked']) == int(r['m']) * int(r['n']) and int(r['mismatches']) == 0 for r in rows)
    assert all(sum(int(r['checked']) for r in rows if r['method'] == m) == 1581924 for m in ('global','group8','auto'))
PY
    else
      "$cxx" -std=c++17 -O3 -Iinclude benchmarks/generate_rect.cpp -o "$out/generate_rect"
      python3 runbooks/matched/run_matched.py run --generator "$out/generate_rect" \
        --benchmark "$out/gpu_bench" --scratch "$out/scratch" --output "$out/timings"
      python3 runbooks/matched/run_matched.py summarize "$out/timings/rect-v1.csv" "$out/timings/rect-v2.csv" "$out/timings/rect-shape-test.csv" --output "$out/summary"
    fi
    ;;
  a3)
    # Use the same source and flags as the five-policy application comparison.
    export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 BLIS_NUM_THREADS=4
    mkdir -p "$out/run/eigen" "$out/analysis"
    e="$out/run/eigen"
    cp runbooks/eigenspectrum/{audit.py,certified_gpu.cu,experiment.py,fetch.py,outward.cpp,scientific-inputs.json} "$e/"
    python3 -m threadpoolctl -i numpy scipy.linalg > "$out/blas.json"
    bash runbooks/eigenspectrum/nearsum/build.sh "$out/backend"
    "$nvcc" -std=c++17 -O3 "-arch=$CUDA_ARCH" -shared -Xcompiler=-fPIC -Isrc/cuda "$e/certified_gpu.cu" -lcublas -o "$e/libcertified.so"
    "$cxx" -std=c++17 -O3 -fPIC -shared -frounding-math -fno-fast-math -ffp-contract=off "$e/outward.cpp" -o "$e/outward.so"
    python3 "$e/fetch.py"
    for input in PPE354 PPE3594; do
      python3 "$e/experiment.py" "$input" --mixed --rounds 7 --nearsum-lib "$out/backend/libnearsum.so"
      python3 "$e/audit.py" "$input"
    done
    book=runbooks/mixed-width
    curl -fL --retry 2 https://math.nist.gov/pub/MatrixMarket2/Harwell-Boeing/bcsstruc2/bcsstk14.mtx.gz -o "$out/bcsstk14.mtx.gz"
    expected=9ec9a34b7df5c84a819ded555a2ef2cb398127b593d24bcd88f5e407b1eaa1aa
    echo "$expected  $out/bcsstk14.mtx.gz" | sha256sum -c -
    "$cxx" -std=c++17 -O3 -fPIC -shared -frounding-math -fno-fast-math -ffp-contract=off "$book/linear_certificate.cpp" -o "$out/linear_certificate.so"
    b="$out/run/bcsstk14"
    python3 "$book/holdout.py" --lib "$e/libcertified.so" --cert "$out/linear_certificate.so" --matrix "$out/bcsstk14.mtx.gz" --output "$b" --rounds 7 --seed 81752 --nearsum-lib "$out/backend/libnearsum.so"
    "$cxx" -std=c++17 -O2 -Iinclude "$book/verify_sparse.cpp" -o "$out/verify_sparse"
    "$out/verify_sparse" "$b/inverse-stiffness.bin" "$b/product.npy" > "$b/exact-audit.csv"
    cp runbooks/eigenspectrum/results/nearsum-a100/analysis/verify_and_summarize.py "$out/analysis/"
    python3 "$out/analysis/verify_and_summarize.py"
    ;;
  cxsc)
    mkdir -p "$out/application"
    cp -R reproduction/application/verified "$out/application/"
    cp -R reproduction/directed reproduction/gpu_{methods,residue,wide}.cuh "$out/"
    cd "$out"
    mkdir -p build/vendor-download build/cxsc-src
    archive=build/vendor-download/cxsc-2-5-4.tar.gz
    curl -fL --retry 2 https://www2.math.uni-wuppertal.de/wrswt/xsc/cxsc/cxsc-2-5-4.tar.gz -o "$archive"
    echo "fd0d824fd94bef3aae55b95e5ef19342b653fe3ff4fb561364e942c809eb616b  $archive" | sha256sum -c -
    tar -xzf "$archive" --strip-components=1 -C build/cxsc-src
    bash application/verified/build_integrated.sh
    python3 directed/build.py
    "$nvcc" -std=c++17 -O3 "-arch=$CUDA_ARCH" -shared -Xcompiler=-fPIC build/directed/api.cu -lcublas -o build/directed/libozaki_interval.so
    python3 application/verified/prepare_structural.py bcsstk06 build/vendor-download
    echo 'af2b577723c04a3305e8c842ad3a389ca9d645efd51f70d638ddc4f99882a842  build/vendor-download/bcsstk06.txt' | sha256sum -c -
    build/verified_integrated_o3 build/directed/libozaki_interval.so build/vendor-download/bcsstk06.txt bcsstk06 9 3251 > solve420.csv
    python3 application/verified/summarize.py solve420.csv
    ;;
esac
