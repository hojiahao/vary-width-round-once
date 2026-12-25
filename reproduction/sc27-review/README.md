# Review artifact for correctly rounded FP64 matrix multiplication

Extract the ZIP and run the following command in its top-level directory on Linux. The CPU tests require Python 3, a C++17 compiler, Boost.Multiprecision and the GMP and MPFR development libraries. On Ubuntu the package names are `build-essential libboost-dev libgmp-dev libmpfr-dev python3`.

```bash
bash check-review.sh
```

The script checks every bundled file against its digest, builds three independent CPU checks, and regenerates the two adversarial input files from their exact rational reference. It recomputes the four- and five-policy trial series from six raw CSVs and checks the archived five-policy summaries. It also reanalyzes the earlier C-XSC full-solve endpoint records and the A100 fresh-replay results in runbooks/eigenspectrum/results/artifact-reproduction-a100/. The fresh replay used the same physical A100 and a different software environment. Its a1/ directory contains the all-coordinate GPU comparisons, a2/ has the randomized matched trials, and run/ and analysis/ give the per-round application timings, bitwise checks and summaries. In env.json the anonymous edition omits the identifying repository commit. SHA256SUMS at the ZIP root fingerprints the precise source and evidence supplied.

## Compare two strategies on your own application

For a recorded application with synchronized wall-clock times, run the following commands from the archive root.

```bash
root=runbooks/eigenspectrum/results/nearsum-a100/run
python3 runbooks/eigenspectrum/paired_timing.py "$root/eigen/PPE3594-timings.csv" uniform auto-mixed --products product1_ms product2_ms
python3 runbooks/eigenspectrum/paired_timing.py "$root/bcsstk14/timings.csv" uniform auto-mixed --products product_ms
```

The tool also accepts a new single-case CSV with one row per method per round, one `total_ms`, disjoint elapsed product columns (milliseconds), and the existing `*_differences` correctness checks. Round zero denotes warm-up. The output contains one row per matched round and a final median for each statistic. Product speedup divides baseline product time by candidate product time; full-program speedup uses the corresponding two total times. Percentage saved divides the elapsed time saved by the matched baseline total. Overlapping kernel timers or nested timers must be reduced to disjoint, wall-clock intervals before passing them here.

PPE3594's products took 58.78% of uniform execution and ran 5.395 times as fast with automatic selection. The complete application ran 1.921 times as fast, saving 4,869.723 ms. For BCSSTK14 the product share was 11.92%, product speedup 1.041, and program speedup 1.0007, a saving of 0.144 ms. Against NearSum the corresponding complete-program savings were 1,044.099 ms and 37.457 ms. All are seven paired-round medians. Comparing with uniform isolates the switch in execution plan within our implementation. Comparing with NearSum includes all differences between two implementations.

## Five-application study

The application comparisons use the five policies and all seven measured rounds per input in `runbooks/selector-transfer/results/a100/raw`. The CPU check compares program savings and policy medians for all ten inputs with the archived CSVs. To render the paired-round figure as a PDF with TikZ and pdfLaTeX, run `python3 runbooks/selector-transfer/manuscript_display.py` from the extracted root. The generated files are in `build/selector-transfer/`. See `runbooks/selector-transfer/README.md` for the calibration and GPU run commands.

## Reproduce the GPU measurements

Use one CUDA-capable GPU. The reference environment used an A100-SXM4-80GB with CUDA 12.8, a C++17 host compiler, GNU Make, patch, curl, Boost.Multiprecision, Python 3, NumPy, SciPy with threaded OpenBLAS, and threadpoolctl. The C++ rectangular input generator uses libstdc++ random distributions. Its 51 input hashes are checked against the included manifest. Allow several GiB of scratch disk for one split and an 8 GiB cuOzBLAS workspace for the application comparison. Three fresh output directories keep independent runs separate. Set CUDA_ARCH for the GPU installed locally.

```bash
export CUDA_PATH=/usr/local/cuda CUDA_ARCH=sm_80
bash run-gpu.sh a1 ./results-a1
bash run-gpu.sh a2 ./results-a2
bash run-gpu.sh a3 ./results-a3
```

| Command | Recorded observations |
|---|---|
| a1 | Generates 97×67 and 1,537×1,025 edge-case outputs and their exact references. Compares 1,581,924 coordinates per GPU policy in both the ordinary and 128×128 panel executions. |
| a2 | Regenerates 51 inputs, runs the four frozen policies in 11 paired rounds, and compares each of the 2,244 calls at 512 reference coordinates. Results include raw timings, per-input medians and totals. |
| a3 | Fetches checksum-pinned scientific inputs, then runs the five policies on PPE354, PPE3594 and BCSSTK14. Uses four BLAS threads and seven measured randomized rounds after warmup. Both dense products and eigenvalue interval endpoints are checked in the ELSES application. Every output of the structural product is also checked against an independent exact integer computation. |

The pinned MIT-licensed cuOzBLAS source and upstream notice are present in runbooks/eigenspectrum/nearsum/. Its build verifies SHA-256 for the archive and the tail-block patch. Reproduction on new data requires public scientific input downloads. For the separate verified C-XSC solver, install CMake, then run `bash run-gpu.sh cxsc ./results-cxsc`. This fetches C-XSC 2.5.4 and BCSSTK06, checks their pinned content, builds the original solver and GPU adapter, then times the two complete solve paths and compares their final interval endpoints.

THIRD-PARTY.md records external dependencies, matrix sources and upstream licenses. Only the upstream cuOzBLAS source archive travels with the package. The bundled GPU and solver timings are observations on the recorded hardware and software.
