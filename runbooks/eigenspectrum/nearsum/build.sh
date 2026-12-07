#!/usr/bin/env bash
# Usage: bash build.sh /path/to/new-or-existing-build-directory
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
repo=$(cd -- "$here/../../.." && pwd)
out=${1:?pass the output directory}
mkdir -p "$out"
out=$(cd -- "$out" && pwd)
cuda=${CUDA_PATH:-/usr/local/cuda}
arch=${CUDA_ARCH:-sm_80}
(cd "$here" && sha256sum --check SHA256SUMS)
stage=$(mktemp -d "$out/build.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
tar -xf "$here/ozblas-1.5a02.tgz" -C "$stage"
vendor="$stage/ozblas-1.5a02"
patch --batch -d "$vendor" -p1 < "$here/final-block-stride.patch"
make -C "$vendor/src/cuda" -j4 blas CUDA_PATH="$cuda" INC_PATH=../../include \
  NVCCFLAGS="-O3 --expt-relaxed-constexpr -arch=$arch -Xcompiler=-fPIC" \
  FLAGS="-O3 -fPIC -I../../include" CG=no CSRMV=no GEMV=no AXPY=no DOT=no NRM2=no
"$cuda/bin/nvcc" -std=c++17 -O3 "-arch=$arch" -shared -Xcompiler=-fPIC \
  -I"$repo/src/cuda" -I"$vendor/include" "$here/nearsum_bridge.cu" \
  "$vendor/lib/libcuozblas.a" -lcublas -lcusparse -o "$stage/libnearsum.so"
mv -- "$stage/libnearsum.so" "$out/libnearsum.so"
