# Artifact Description for Vary the Width, Round Once

## Contributions and supporting artifacts

| Artifact | Contribution and evidence in the paper |
| --- | --- |
| A1. Correctly rounded product | The row and column width bound selects enough modular channels to recover an exact dot product before its single binary64 rounding. Constructed inputs exercise exact ties, cancellation, signed underflow and overflow. See the table of output-bit comparisons. |
| A2. Grouping and selection | Controlled four-policy trials measure the cost of uniform execution, fixed 8- and 32-bit bins and the frozen selector. The 51-input A100 comparison underlies Figures 2 and 3 and contributes one device to Figure 6. Table 10 and Figure 9 compare the mixed and calibrated selectors across ten scientific inputs on A100. |
| A3. Complete scientific applications | The verified electronic-structure and structural-mechanics applications measure whole-solve time with identical product bits and interval endpoints across five policies. Table 7 contains the original results. A separate clean build tests repeatability on the same A100. The C-XSC records give supporting endpoint checks for Table 5. |

## Setup common to A1–A3

Extract the companion archive `sc27-review-artifact.zip`. The file `SHA256SUMS` identifies its contents. The root README describes the entry points. Run `bash check-review.sh` for a CPU-only check of the numerical references and recorded timings. The CPU-only path recompiles the arithmetic tests, regenerates the three rows of Table 7, and compares all ten regenerated Table 10 rows to the manuscript. A separate command under A2 regenerates Figure 9. For fresh GPU timings, follow the GPU procedures from the same directory. Keep each run in a separate output directory.

One A100-SXM4-80GB, an Intel Xeon Platinum 8350C CPU and four OpenBLAS threads were used for the clean reproduction. The external backend reserves an 8 GiB workspace in addition to input, result and library allocations. Use a CUDA development installation with nvcc and cuBLAS. The clean host ran Ubuntu 24.04.4, driver 570.195.03, CUDA 12.8.93, G++ 13.3.0, CMake 3.28.3, Boost 1.83, GMP 6.3.0, MPFR 4.2.1, NumPy 1.26.4, SciPy 1.11.4, threadpoolctl 3.1.0 and OpenBLAS 0.3.26 (pthreads). The Python BLAS introspection in the application instructions must report the intended four threads for comparable timings. The third-party inventory lists packages, sources, access terms and the original cuOzBLAS release SHA-256. [Ubuntu](https://releases.ubuntu.com/noble/) · [CUDA Toolkit](https://developer.nvidia.com/cuda-12-8-0-download-archive) · [CMake](https://cmake.org/) · [GCC](https://gcc.gnu.org/) · [Boost](https://www.boost.org/) · [GMP](https://gmplib.org/) · [MPFR](https://www.mpfr.org/) · [NumPy](https://numpy.org/) · [SciPy](https://scipy.org/) · [OpenBLAS](https://www.openmathlib.org/OpenBLAS/) · [threadpoolctl](https://github.com/joblib/threadpoolctl)

### Reproduction times

Minutes below are elapsed times for one clean build and trial on the same physical A100 used for the original full-application comparison. Each measurement includes process startup. Adding the A1 and A2 rows only incurs the shared compilation once. Provisioning a GPU instance and fetching its base image depend on the provider. The development image already contained the CUDA toolkit. Additional host packages took 0.19 min to install on this host. A local source-bundle transfer took 0.07 min. Input download times depend on the network.

| Artifact | Setup (min) | Execution (min) | Analysis (min) |
| --- | --- | --- | --- |
| A1 | 0.44 shared CMake configure and build, plus 0.002 to stage saved inputs | 0.031 for three CPU tests and both GPU paths | Output comparisons are integrated in execution. Allow 0.02 to inspect the returned rows. |
| A2 | Reuse A1 build, plus 0.34 to generate and hash 51 inputs | 0.51 for 11 warmed rounds on four policies | 0.02 to compute case medians and compare policies |
| A3 | 0.42 to compile backends and auditor, plus 0.12 to download input data | 5.54 for all three complete five-policy trials (0.04, 5.31 and 0.18 for PPE354, PPE3594 and BCSSTK14) | 0.23 for independent audits and paired summaries |

A1 setup used two pre-generated operands with known hashes. Reconstructing them from the generative recipe adds preparation time. The other GPU models, historical C-XSC timings and kernel profiles in the paper have archived records. The elapsed times above describe the stated A100 workflows.

### A1. Exact outputs

Generate or stage the two edge cases and validate their digests. Compile the independent host reference tests and run them. Run the CUDA driver first on the whole product, then with 128-by-128 panels. Each pass tests uniform, fixed 8-bit and automatic execution against the same reference. The inputs have 1,575,425 and 6,499 output coordinates. Expect zero bit mismatches in all six rows of each pass. The CPU suite separately checks exact rounding against MPFR, modular dot products and the rectangular interface.

### A2. Matched product timings

Generate the three 17-case splits and verify their input hashes. Warm each policy before the timed call. Collect 11 randomized paired rounds on each of the 51 inputs for four policies and check 512 reference coordinates per call. Inspect each of the resulting 2,244 records for mismatches. Compute the median per policy per input and sum across all 51, giving each input equal weight. On the clean host, the summed times in milliseconds were 283.488 (uniform), 247.018 (8-bit), 237.652 (32-bit) and 236.508 (selector). The original A100 series had the same ordering. The term “32-bit” denotes a bin width for grouping rows or columns.

**Calibrated selection across five applications (Table 10 and Figure 9).** The bundle includes the four-stage calibration profiler, 845 synthetic timings and fitted coefficients, the original application protocols, the ten inputs' five-policy per-round timings, and the ten-row table and figure sources. The eight primary inputs and two separately registered extensions are identified in the protocols. Differences pair measurements from the same round on the same input. Run the CPU-only check for Table 10. To regenerate both Table 10 and the Figure 9 PDF from the raw CSVs, install pdfLaTeX, TikZ, standalone and the Libertine fonts and run:

```sh
python3 runbooks/selector-transfer/manuscript_display.py
```

The script reports complete-program and summed target-product times separately. Figure 9 shows each measured round for the two inputs whose calibrated target products were faster in all seven rounds. Table 10 includes all ten inputs. The calibration and application runbooks specify dependencies and timing boundaries for a fresh GPU experiment. The earlier A1–A3 reproduction times above were collected in a separate experiment.

### A3. Verified scientific applications

Use the four pinned ELSES Matrix Market files in the application manifest and the NIST BCSSTK14 matrix. Compile the outward-rounding routines, the INT8 product, the pinned cuOzBLAS NearSum with its tail-block fix and the independent auditor. Set the CPU BLAS thread count before importing NumPy or SciPy. Run one warmup followed by seven randomized rounds for each of the five policies on each problem. Measure from the in-memory CPU solve through the final enclosure. Check every product coordinate and every interval endpoint across policies outside the timer. Recheck the structural product with the independent integer implementation and run the eigenspectrum audit. [ELSES source manifest](https://isspns-gitlab.issp.u-tokyo.ac.jp/) · [NIST BCSSTK14](https://math.nist.gov/pub/MatrixMarket2/Harwell-Boeing/bcsstruc2/bcsstk14.mtx.gz) · [RIKEN cuOzBLAS](https://www.r-ccs.riken.jp/labs/lpnctrt/projects/ozblas/)

For a comparison of two policies, subtract their complete times within each round, then take the median of those seven differences. In the clean run the mixed selector finished earlier than NearSum in all seven rounds for each problem. The median paired savings were 1.171 ms (PPE354), 1.054 s (PPE3594) and 35.987 ms (BCSSTK14). Five-policy outputs and endpoints matched in every comparison. A direct comparison against this implementation’s uniform policy on PPE3594 saved 4.901 s (47.18%) in the clean run. For BCSSTK14, the original five-policy series saved 0.144 ms against uniform execution, with four wins. The clean series saved 3.910 ms, with five wins. The original and clean series each use their own seven paired rounds.

Use the original archived timings to regenerate the printed values in Table 7. Table 7 uses the five-policy series. The archive also reports the medians of the earlier, separate four-policy trial. The manuscript describes the clean build separately. Historical C-XSC results can also be reanalyzed from their CPU/GPU endpoint and timing records. A fresh run of that optional solver requires its separately distributed library. [C-XSC](https://www2.math.uni-wuppertal.de/wrswt/xsc/cxsc_new.html)
