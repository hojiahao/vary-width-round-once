#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
cuda=${CUDA_PATH:-/usr/local/cuda}
arch=${GPU_ARCH:-80}
# RIKEN R-CCS release v3.5.7, bundled with its MIT license. Source archive:
# https://codeload.github.com/RIKEN-RCCS/GEMMul8/tar.gz/d8d390125964c7f1c60d5f1e0e5d9656e5614852
archive=GEMMul8-3.5.7.tar.gz
echo "52e9aceb8111f9f54836b7888480e8418cc94a8a51ccaad941f5e6d11e928dce  $archive" | sha256sum -c -
mkdir -p build
tar -xzf "$archive" --strip-components=1 -C build

# The regular INT8 API shares a header with FP8 and cuBLASLt. CUDA 12.6
# cannot parse those unused descriptors. Reject calls to them explicitly.
header=build/src/oz2/common/handle.hpp
sed -i -e '234,256c\        throw "cuBLASLt disabled in this INT8-only comparison";' \
       -e '307,310c\    throw "cuBLASLt disabled in this INT8-only comparison";' \
       -e '340,343c\    throw "cuBLASLt disabled in this INT8-only comparison";' "$header"

# Instantiate only the FP64 input/output, ordinary cuBLAS interface.
make -C build -j"${JOBS:-6}" lib/libgemmul8.a BACKEND=cuda CUDA_PATH="$cuda" \
    GPU_ARCH="$arch" OPS=gemm OZ2_BACKENDS=INT8 GEMM_TYPE_TRIPLES_REAL=d_d_d \
    GEMM_TYPE_TRIPLES_COMPLEX= GEMMLT_BACKEND_CODES= CORE_TYPES=double \
    CORE_UNDO_TRIPLES=double_double_double
"$cuda/bin/nvcc" -std=c++20 -O3 -arch="sm_$arch" -Xcompiler -fPIC -shared \
    -Ibuild/include bridge.cu build/lib/libgemmul8.a -lcublas -lcublasLt \
    -Xlinker -z -Xlinker defs -o libgemmul.so
