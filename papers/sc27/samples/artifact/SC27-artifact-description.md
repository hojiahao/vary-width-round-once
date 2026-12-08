# SC27 Artifact Description Appendix

**Vary the Width, Round Once: Correctly Rounded FP64 Matrix Multiplication on GPUs**

Author worksheet for the mandatory online AD form, updated 8 December 2026. The SC27 public instructions specify two parts and six identification fields per artifact. The conference site currently marks its reproducibility GitHub template as forthcoming. The submission system generates the appendix from the form. [SC27 field descriptions](https://sc27.supercomputing.org/program/papers/ad-ae-appendices/) · [SC27 Reproducibility Initiative](https://sc27.supercomputing.org/program/papers/reproducibility-initiative/)

## Part 1. Contributions and artifacts

The artifacts include the exact-product implementation, a baseline rule for modular products, and the mixed-width rule tested after development on PPE3594. The mixed-width runbook supplies the decision coefficients, per-application raw timings, fixed-policy controls, output-bit checks and a fresh-process repeat of the held-out structural solve.

**C1.** A row and column width certificate supports correctly rounded binary64 dot products on an INT8 GPU backend, with exact fallback. **C2.** A frozen selector chooses an execution granularity from the input widths and padded dimensions. **C3.** Directed rounding of the exact residual supports interval certificates in a verified linear solver.

| Artifact | Contribution | Paper evidence reproduced |
| --- | --- | --- |
| A1. Exact product kernels, edge inputs and independent integer/rational references | C1 | Numerical theorem implementation and output-bit checks in “Output bits and external implementations” |
| A2. Uniform, grouped and automatic GPU plans, benchmark operands, timing logs and analyses | C2 | Figure 1 (channels and crossover), Figure 2 (51 per-input comparisons), Figure 3 (shape sensitivity), Figure 4 (per-stage GPU profiles), Figure 5 (NearSum comparison), Figure 6 (51 matched inputs on A100, H100 NVL, H200, B200, B300 and RTX PRO 6000), Figure 7 (controlled width densities), strategy timings, decision-rule ablations and captured product replays |
| A3. Directed-rounding extension, C-XSC integration and captured certificate inputs and endpoints | C3 | Verified-solve timing table, endpoint comparisons and policy attribution |

The additional five-family study for C2 uses 845 synthetic stage timings, ten inputs and seven randomized paired rounds per input on an A100. The source checkout includes `runbooks/selector-transfer` with the frozen protocols, calibration data and coefficients, per-round logs for all five policies and source to regenerate the whole-program table and paired plot. Call-time sums include all target products per program. The separate full on-host archive also contains the checkable scientific outputs. The anonymous review ZIP includes the raw five-policy timing logs, the frozen calibration, the A100 application runbooks and the sources for Table 10 and Figure 9.

## Part 2. Artifact identification

### Shared setup and access

**Signed version.** [Implementation, reference tests and benchmark programs](https://github.com/hojiahao/vary-width-round-once). The raw experimental archives are catalogued separately below. Use a reviewer-accessible anonymized copy for the review form.

The archive consists of two Zstandard tar files, file-level SHA-256 lists, outer digests, verification programs and a restore guide. The core contains 890 files. The second volume contains all 51 rectangular inputs. Seven large ETH input files are represented by their generator, original references and digests. Their 30,064,885,872 reconstructed bytes matched the digests from the experiment. Real application inputs include 54 complete product captures and five pairs of certificate operands and reference endpoints.

The original A100 benchmarks used one NVIDIA A100-SXM4-80GB per product, driver 580.159.03, CUDA 12.8.93 and cuBLAS for INT8/INT32 and binary64 GEMMs. Clocks were unlocked. The input generator used GCC/libstdc++ 15.2 on Linux x86-64. CPU reference tests use C++17, Boost.Multiprecision, GMP and MPFR. Archive verification needs Python 3 and zstd. The solver additionally uses CMake and GNU++11 for C-XSC 2.5.4. Upstream data provenance is recorded in `data/README.md`, `results/application/README.md` and `results/verified/README.md`. [CUDA 12.8](https://docs.nvidia.com/cuda/archive/12.8.0/) · [GCC](https://gcc.gnu.org/) · [Boost](https://www.boost.org/) · [GMP](https://gmplib.org/) · [MPFR](https://www.mpfr.org/) · [CMake](https://cmake.org/) · [Python](https://www.python.org/) · [Zstandard](https://facebook.github.io/zstd/) · [C-XSC](https://www2.math.uni-wuppertal.de/wrswt/xsc/cxsc_new.html)

The B200 matched-input supplement includes timings and 512 exact-reference checks per input for each of four policies over 11 rounds. The RTX PRO 6000 supplement includes raw data from two runs of the 51 inputs on the same GPU allocation, the ELSES PPE354/PPE3594 matrices, eigenpair verification, paired policy timings and independent rational checks. The six-device figure and plan-headroom table report a single RTX value per policy comparison. For each policy we average the totals from the two processes before computing the percentage saved. The experiment requirements and file-level checksums accompany each workload.

**Measured reviewer workflow.** The [review-form text and timing table](SC27-review-form.md) give setup, execution and analysis in minutes for A1, A2 and A3. A fresh installation on the same physical A100 tested the two complete edge inputs, the 51 four-policy timed inputs and all three five-policy applications. The compact ZIP contains the review instructions, selected raw records, file digests and licenses. The repository above identifies the authors. Supply the compact archive through a reviewer-accessible anonymous location when entering the conference form.

### Supplementary archive and historical runs

The commands below use paths inside the full archive. For the compact review bundle use its root README. The clean run tested the A100 paths enumerated in the review form. C-XSC timing series and additional GPU models below describe earlier measurements.

From the unpacked release directory, verify the download and extract the two volumes into a fresh working directory. Run all subsequent shell examples inside the restored `ozaki-local/` directory with `nvcc` on PATH. The dated release includes `RESTORE.zh.md` for standalone large-input recovery.

```sh
sha256sum -c ARCHIVES.sha256
python3 verify.py
mkdir -p run
tar --zstd -xf raw-evidence.tar.zst -C run
tar --zstd -xf rectangular-matrices.tar.zst -C run
cd run/ozaki-local
mkdir -p replay
```

### A1. Exact arithmetic and reference comparisons

**Inputs and workflow.** Build host reference tests, compile the CUDA benchmark, and run the two constructed matrices against their archived reference bit patterns. Python Fraction supplied the exact rational references. A second pass exercises the 128-by-128 panel entry point.

```sh
make test
nvcc -O3 -std=c++17 -arch=sm_80 gpu_bench.cu -lcublas -o build/ad_gpu_bench
build/ad_gpu_bench 1 replay/edges.csv --methods=global,group8,auto \
    --paired-warmup build/rounding-inputs/allcr*.bin
build/ad_gpu_bench 1 replay/panels.csv --methods=global,group8,auto \
    --paired-warmup --panel-size=128 build/rounding-inputs/allcr*.bin
```

**Expected results and analysis.** All three policies return zero bit mismatches in each pass across 1,581,924 coordinates. Inspect `results/correctness/coverage.csv` for the exact ties, subnormal values, signed-zero underflows and overflow cases. For the external-library comparison, `results/external/REPORT.md` gives the GEMMul8 3.5.7 q20 and cuOzBLAS 1.5 alpha 02 NearSum configurations. The source revision and tail-block correction are pinned in the release. On the first row-scaled 8192 input, GEMMul8 fast mode differed at 906 of 67,108,864 coordinates. The archived CPU witness calculations identify those coordinates. [GEMMul8 revision](https://github.com/RIKEN-RCCS/GEMMul8/tree/d8d390125964c7f1c60d5f1e0e5d9656e5614852) · [cuOzBLAS](https://www.r-ccs.riken.jp/labs/lpnctrt/projects/ozblas/)

### A2. Width grouping and policy selection

H100 NVL used CUDA 13.2 and the same four policies, 11 paired rounds and 512 reference coordinates per input as the other five GPUs. The full timing records and input hashes are in `experiments/results/h100-20261204/`. The six-device figure and plan-headroom table use the six-device summary; repeated RTX timings receive equal weight within their device. The B300 record contains the 51 A100 inputs reproduced and hash-checked on B300, 24 controlled width-density cases, six kernel ridge GEMM operands and an instrumented profile on two original cases. The archive includes every paired timing, reference counts, operand hashes, the CUDA environment, the analysis scripts and the Nsight Systems trace. Four certified policies each matched 512 witnesses per rectangular input in all 11 rounds. Each density input was also checked at 32 points spread across the four width combinations. The six linear-kernel products were checked at 3,072 sampled positions on the GPU and every entry was independently recomputed on the CPU. The primary cross-device comparison uses the frozen selector. Calibration records identify the independent seed and shape test sets.

**Inputs and workflow.** Build the fixed-bin variant, then run 11 paired rounds for each of the 51 stored workloads. The three families have 17 inputs each. Each measured call scans, plans, executes and synchronizes. The benchmark warms each policy immediately before its timed call. The historical frozen-rule comparison used the first command below for each split. The later four-way sensitivity analysis added 32-bit bins in the second command.

```sh
bash buckets/build.sh
for split in rect-v1 rect-v2 rect-shape-test; do
    build/ad_gpu_bench 11 "replay/$split-frozen.csv" --methods=global,group8,auto \
        --paired-warmup "$split"/*.bin
    build/gpu_bench_buckets 11 "replay/$split-four.csv" --methods=global,group8,group32,auto \
        --paired-warmup "$split"/*.bin
done
```

**Expected results and analysis.** Take the median time per method and input, then sum across inputs with equal weights. The frozen rule selected the faster of its two candidates in 48 of 51 inputs. In the later run, archived totals for uniform, 8-bit, 32-bit and automatic execution were respectively 284.0498, 247.3854, 238.0036 and 236.8163 ms. Repeat timings can change with clocks and scheduling. Check the source values in `results/selector/summary.csv`, `results/buckets/head-to-head.csv` and the 11-round CSVs. Figure 1 draws on `results/a100-fixed.csv` and `results/shapes.csv`, and Figure 2 uses the four-policy timings. Figure 3 recomputes the aggregate after omitting each shape. Figure 4 shows independently computed stage and whole-call medians from the five profiled rounds in `results/profile/stage-raw.csv`. Reproduce the fixed-32 comparison and the leave-one-shape-out calculation with `python3 buckets/paired_fixed32.py` in the updated source tree. The plotting programs and input data accompany the manuscript in `figures/`. For the ablation table, run `ablate_selector.py` on the recorded features and per-input medians; its `results/selector/ablation.csv` gives the hits and the aggregate excess over the faster candidate on each input. Figure 5 uses the three five-round splits in `results/external-rect/`.

### A3. Verified solves and directed endpoints

**Inputs and workflow.** The directed kernel constructs both endpoints of the exact residual for C-XSC LinSolve. The following commands build the bridge and solver, then run the 420-by-420 structural stiffness input with the first unit vector as the right-hand side. The 40-, 66- and 1086-dimensional solves and the distinct order-1701 certificate replay are documented in `results/verified/README.md`.

```sh
python3 directed/build.py
nvcc -arch=sm_80 -O3 -std=c++17 --shared -Xcompiler=-fPIC \
    build/directed/api.cu -lcublas -o build/directed/libozaki_interval.so
bash application/verified/run_stage.sh
bash application/verified/build_integrated.sh
build/verified_integrated_o3 build/directed/libozaki_interval.so \
    build/vendor-download/bcsstk06.txt bcsstk06 9 3251 > replay/solve420.csv
```

**Expected results and analysis.** Check all returned solution endpoints for bitwise equality with the single-threaded C-XSC solver. Group timings by CPU or GPU and compute the median of the per-round paired ratios. The 420-dimensional case returned the same 840 endpoints in every pair and gave a paired speedup of 1.56. The same-GPU policy comparison selected uniform execution in all nine trials. The comparison attributes the complete-solve improvement to GPU certificate construction. Reference records are `results/verified/final-bcsstk06.csv`, `policy-summary.csv` and `solve-times.csv` in the same results directory.


### Accumulator boundary and external library comparison

Build the integer-boundary test with `nvcc -std=c++17 -O3 -arch=sm_80 correctness/int32_transition.cu -lcublas -o build/int32_transition` and compare the two branch counters and output values with `results/int32-edge/transition.csv`. The five-round cuOzBLAS comparison used the three saved rectangular splits, the patched NearSum executable, and an 8 GiB workspace. Each split's raw CSV includes the tested reference count per input.

### Two-seed transfer of five previously profiled plans

The cross-seed transfer comparison in the grouping subsection uses the archived five-policy A100 measurements for 42 inputs with matching shapes and independently seeded counterparts. Its standalone archive `sc27-plan-transfer-20261203.zip` contains a Python 3.9+ script, the 42-case manifest, both raw timing files, aggregate and per-case outputs, and SHA-256 hashes. From the extracted archive run:

```sh
sha256sum -c SHA256SUMS
python3 transfer_policy.py --source inputs --manifest inputs/manifest.csv --output regenerated
diff outputs/case-times.csv regenerated/case-times.csv
diff outputs/summary.csv regenerated/summary.csv
```

The analysis validates 1,890 timing records against coordinates, method names, dimensions, reference coverage and round sets. Seven shapes each have three distributions and two seed sets. Each method has nine rounds. In both evaluation directions the test times come exclusively from the other seed set. The two directions total 215.031 ms for shape alone and 212.862 ms for shape plus family. The retrospective five-plan minimum is 211.466 ms. Family labels and prior profiles are supplied in this analysis, and acquisition time is excluded. This comparison can be regenerated on a CPU.

### H200 matched products and complete applications

The H200 artifact includes the original 51-input generator and reference digests, the C++17/CUDA sources and binaries, each timing round, and the application inputs, numerical outputs and analysis scripts. Unpack `ozaki-h200-experiments-20261204.tar.zst` and run `sha256sum --quiet -c SHA256SUMS` from `h200-20261204/`. The 51 products each have eleven rounds of four policies and 512 reference outputs per input. The median time for each input is computed before summing across a family.

The California housing experiment times a spatial Gaussian-process fit and joint posterior prediction. The UCI Adult application times CSV reading, preprocessing, fitting and classification; a second endpoint starts with the processed features. The diabetes application times all three model fits and predictions after feature preparation. Each study compares all four policies on the same H200. The timing CSVs identify the randomized order and warmup rounds. The individual READMEs list independent reference checks, output hashes and bootstrap procedures. No complete application showed a resolved end-to-end advantage of the frozen selector over uniform execution.

### A100 mixed-width selector and held-out structural solve

The A100 mixed-width study is reproduced from the repository directory `runbooks/mixed-width/`. Its `results/` directory contains the two BCSSTK14 process records, fixed development inputs and policy summaries used by the paper’s A100 applications table and paired-solve figure. The repeat uses the same structural matrix, in a fresh process with a new shuffle seed. The 14-product segmentation experiment measures complete product calls including transfers.

The five-policy A100 trial added cuOzBLAS NearSum 1.5 alpha 02, with the same tail-block correction and an 8 GiB workspace. It ran one warmup and seven randomized rounds per problem in a single process with four CPU BLAS threads. The clock included the CPU solve, transfers, dense products and final verification. For each problem, every policy agreed on every bit of both interval endpoints and the underlying products. In the order PPE354, PPE3594 and BCSSTK14, the median paired differences in complete time (NearSum minus mixed selector) were 0.958 ms, 1.044 s and 37.457 ms. Reproduction commands and the external bridge are in `runbooks/eigenspectrum/`. The five-policy run is separate from the four-policy paired-solve figure and structural repeat.
