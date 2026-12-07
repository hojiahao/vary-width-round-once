# Vary the Width, Round Once

C++17 and CUDA code for correctly rounded FP64 matrix multiplication. For each output, the implementation recovers the exact dot product of the finite binary64 inputs, then rounds once to binary64 using round-to-nearest, ties-to-even. Rows and columns with similar exponent spans can share an INT8 residue computation. Blocks that exceed the available modulus range use a wide integer accumulator.

*Vary the Width, Round Once: Correctly Rounded FP64 Matrix Multiplication on GPUs* asks when a few wide dot products make the rest of a matrix product unnecessarily expensive. The experiments measure how much time grouping can save after paying for planning, packing, reconstruction and wide accumulation. The complete applications include electronic eigenvalue verification and a certified structural solve.

## Manuscripts and experiments

| Artifact | Entry points |
|---|---|
| ICML 2027 manuscript source and figures | [Main LaTeX file](papers/icml2027/example_paper.tex) · [Figures](papers/icml2027/figures/) |
| SC27 manuscript source and figures | [Main LaTeX file](papers/sc27/samples/sigconf.tex) · [Figures](papers/sc27/samples/figures/) |
| Correctly rounded products | [CPU implementation](src/matmul.cpp) · [GPU selection and dispatch](src/cuda/gpu_methods.cuh) · [Residue computation](src/cuda/gpu_residue.cuh) · [Wide accumulation](src/cuda/gpu_wide.cuh) |
| GPU comparisons and full scientific applications | [Six-device protocol](runbooks/matched/) · [Electronic eigenvalue verification](runbooks/eigenspectrum/) · [Mixed-plan selector, independent structural solve and segmented bounds](runbooks/mixed-width/) |

## What the A100 experiments show

The mixed-plan selector compares uniform execution and two ways to group rows and columns. A group can use wide accumulation while the others continue through the modular backend. The 8- and 32-bit settings describe the width of a **bin for grouping indices**. Both compute the same correctly rounded FP64 output.

On the PPE3594 electronic eigenproblem, uniform execution took 10.716 s and automatic selection took 5.890 s, comparing medians over seven rounds of the full solve and verification. The selector chose 32-bit bins for both products in every measured round. On the smaller PPE354 problem it chose uniform execution. On the independently chosen BCSSTK14 structural solve, the selector beat uniform execution in four of the first seven rounds. In a fresh-process repeat it won 27 of 31 rounds, with a median paired saving of 1.61 ms on a roughly 230 ms application. An independent integer implementation checked all 3,261,636 BCSSTK14 product entries against the GPU output.

In a separate A100 trial, five policies solved the same problems, including cuOzBLAS NearSum. The median complete PPE3594 solve took 6.327 s with NearSum, 5.287 s with the automatic policy and 10.156 s with uniform execution. Within each of seven rounds, the automatic policy saved between 0.882 and 1.060 s over NearSum. On BCSSTK14 the median paired saving over NearSum was 37.457 ms, while the automatic and uniform policies had nearly identical times. All five policies agreed bit for bit on every dense product and interval endpoint in this trial. [Raw timings, audit records and reproduction script](runbooks/eigenspectrum/results/nearsum-a100/)

A separate A100 trial tightened the CRT range bound by splitting the dot-product dimension into 16 segments. This reduced the modular work for some inputs. When scanning, planning, transfers and reconstruction were included, all 14 measured products had higher median call time than the same selector with its original bound. [Protocols, timings and correctness checks](runbooks/mixed-width/)

## Build and test

The CPU implementation uses a C++17 compiler, CMake 3.18 or later, and Boost headers. The independent rounding tests also require MPFR and GMP development headers and libraries.

```sh
git clone https://github.com/hojiahao/vary-width-round-once.git
cd vary-width-round-once
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure
mkdir -p runs
build/generate_rect runs/smoke.bin sparsehard 16 16 16 20261204 256
build/residue_replay runs/smoke.bin
```

To run the CUDA benchmark on an A100, install the CUDA Toolkit and cuBLAS, then build for SM 80. Set `CMAKE_CUDA_ARCHITECTURES` to the compute capability of your device.

```sh
cmake -S . -B build-gpu -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
  -DOZAKI_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build build-gpu --parallel 2 --target gpu_bench
build-gpu/gpu_bench 7 runs/smoke-timing.csv \
  --methods=global,group8,group32,auto-mixed --paired-warmup runs/smoke.bin
```

The CPU interface takes row-major `A` and `B`. Binary benchmark cases contain `A` and the transpose of `B`, followed by reference coordinates and their expected bits. The runbooks identify the inputs, timing boundaries and accuracy checks for each study. [Build and input formats](docs/build.md)
