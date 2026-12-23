# Vary the Width, Round Once

A C++17 library and CUDA benchmark for correctly rounded FP64 matrix multiplication. Each output is the exact dot product of the finite binary64 inputs rounded once to the nearest binary64 value, with ties to even.

Grouping rows and columns by exponent span lets each output block use a different number of residue channels. The GPU computes the modular products with INT8 matrix multiplication. Blocks that exceed the available range use a wide integer accumulator.

## Build and test on CPU

Use CMake 3.18 or later, GCC or Clang, and Boost headers. The reference tests also require MPFR and GMP development packages. On Debian and Ubuntu, install `cmake`, `g++`, `make`, `libboost-dev`, `libmpfr-dev` and `libgmp-dev`.

```sh
git clone https://github.com/hojiahao/vary-width-round-once.git
cd vary-width-round-once
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
(cd build && ctest --output-on-failure)
```

Generate a small case and check all 256 output entries against the stored reference bits. Choose a fresh file name for each run.

```sh
mkdir -p runs
build/generate_rect runs/smoke.bin sparsehard 16 16 16 20261204 256
build/residue_replay runs/smoke.bin
```

## Use the C++ library

Link the `ozaki_gemm` CMake target and include [matmul.hpp](include/matmul.hpp). Supply row-major vectors for an `m × k` matrix and a `k × n` matrix. The result is a row-major `m × n` vector.

```cpp
#include "matmul.hpp"

const std::vector<double> a{1, 2, 3, 4};
const std::vector<double> b{5, 6};
const auto c = ozaki::matmul(a, b, 2, 1, 2, 32);  // {17, 39}
```

The last argument is the grouping bin width in bits. Zero selects a single uniform plan. Values such as 8 and 32 change the grouping granularity while preserving the FP64 rounding rule.

## Benchmark on a GPU

Install the CUDA Toolkit with cuBLAS. This example targets an A100 and reuses the case generated above. Set `CMAKE_CUDA_ARCHITECTURES` to match your GPU.

```sh
cmake -S . -B build-gpu -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
  -DOZAKI_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build build-gpu --parallel 2 --target gpu_bench
build-gpu/gpu_bench 7 runs/smoke-timing.csv \
  --methods=global,group8,group32,auto-mixed --paired-warmup runs/smoke.bin
```

The benchmark writes per-run timings and reference checks to `runs/smoke-timing.csv`. The four methods compare a uniform plan, two fixed bin widths and automatic selection on identical inputs.

## Reproduce the measurements

To check the archived results on a CPU, install Python 3 and the build
dependencies above. From the repository root, build the offline bundle and
run its checks in a fresh directory.

```sh
python3 reproduction/sc27-review/package.py build/sc27-review.zip
python3 -m zipfile -e build/sc27-review.zip build/replay
bash build/replay/sc27-review-artifact/check-review.sh
```

The script checks file hashes, runs the CPU reference tests and recomputes
the summaries from the archived GPU measurements. The [replay guide](reproduction/sc27-review/README.md)
also explains how to collect new GPU measurements.

- [Build options and binary input format](docs/build.md)
- [Cross-device benchmark protocol](runbooks/matched/)
- [Archived timings and input shapes](experiments/results/timings/)
- [Eigenvalue verification](runbooks/eigenspectrum/)
- [Mixed-width selection and structural solves](runbooks/mixed-width/)
