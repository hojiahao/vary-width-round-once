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

For a CPU reference with arbitrary finite binary64 coefficients, use
`ozaki::reference_gemm` from the same library. The two flags select the
stored orientations of the operands. The CPU evaluates
`alpha * op(A) * op(B) + beta * C` exactly before rounding each output once.

```cpp
#include "reference_gemm.hpp"

using ozaki::MatrixOp;
const auto result = ozaki::reference_gemm(MatrixOp::transpose, MatrixOp::normal,
    2, 1, 2, 0.5, {1, 2, 3, 4}, {5, 6}, 2.0, {1, 2});  // {13.5, 21}
```

The dimensions describe the logical product after the transposes.
The GPU benchmark measures the product term with A and B-transpose stored
as contiguous rows. The CPU test compares all four orientations and the
complete scaled update against MPFR.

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

### Check the single-rounding scaled update

The optional [CUDA backend](src/cuda/gpu_affine.cuh) evaluates
`alpha * op(A) * op(B) + beta * C` on contiguous row-major device buffers.
`ozaki::gpu_affine_gemm` accepts all four transpose combinations and finite
binary64 inputs. It accumulates the signed triple products and the scaled
prior at a common spacing of 2^-3222 before rounding once. This independent
wide-integer path supports in-place updates to C. The performance benchmark
above measures the grouped product path.

With the CUDA build configured above, compare against the exact CPU reference.
The host mode exercises the index and arithmetic routines without launching
a kernel. The default mode executes the CUDA kernel.

```sh
cmake --build build-gpu --target test_gpu_affine
build-gpu/test_gpu_affine --host-only
build-gpu/test_gpu_affine
```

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
- [Prepare and run the A100, B300 and dual-GPU experiments](runbooks/next_gpu/)
- [Calibrate adaptive partitions and compare recovery, packing and repair](runbooks/selector-transfer/joint-protocol.md)
- [GPU eigensolve and interval verification](runbooks/eigenspectrum/gpu-protocol.md)
- [C-XSC linear solves with OpenBLAS and OpenMP](runbooks/verified-solve/)
- [Cross-device benchmark protocol](runbooks/matched/)
- [Archived timings and input shapes](experiments/results/timings/)
- [Eigenvalue verification](runbooks/eigenspectrum/)
- [Mixed-width selection and structural solves](runbooks/mixed-width/)

## Replay additional trials

The following CPU commands read the recorded timings directly from this checkout.
Use Python 3.10 or newer. The first two checks separate plan selection from the
time spent executing a plan. The remaining checks recompute the blocks selected
for short products, compare each library on inputs where it passed the output
checks, and audit a 20-modulus truncation and repair experiment.

```bash
study=experiments/results/timings/sc27-runpod-20261223
python3 -IB runbooks/matched/selector_risk.py
python3 -IB runbooks/matched/selector_cross_gpu_risk.py
python3 -IB runbooks/matched/hybrid_gate/audit.py "$study/block32" --manifest runbooks/matched/hybrid_gate/manifest.csv
python3 -IB runbooks/matched/hybrid_gate/audit.py "$study/block56" --manifest runbooks/matched/hybrid_trial/manifest.csv
python3 -IB runbooks/matched/hybrid_peers/audit.py "$study"/joint{51,60,7,6,56,32,8192}
python3 -IB runbooks/matched/truncation/audit.py "$study/trunc8192"
```

The 212-input comparison pools the first six joint suites. The separate
`joint8192` suite contains three larger square inputs. Ratios use sums of
per-input medians on each comparator's eligible subset.

The [timing records](experiments/results/timings/) group the A100 kernel and
partition trials under `sc27-a100-20261222` and `sc27-a100-variants-20261222`.
The `sc27-a100-selector-20261223` directory holds the original, unseen and
application matrices' timing records. The [structural vibration guide](runbooks/independent-large/)
describes the two NIST input files and the independent CPU checks. Its
processed records are under `sc27-independent-large-20261223`. The
[ECG and seismic guide](runbooks/locality-transfer/) includes input
checksums, dependency setup and a CPU replay of the archived products.

Use the [plotting scripts](tools/plots/) to regenerate charts. Matplotlib,
NumPy and pdfLaTeX with PGF, standalone and Libertine are required for PDF
output. The following command regenerates the hybrid selection diagram as
TikZ source from the 56-input trials. It needs only the Python standard library.

```sh
python3 -B tools/plots/make_hybrid_regions.py experiments/results/timings/sc27-runpod-20261223
```
