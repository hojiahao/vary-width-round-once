# Choosing a width for correctly rounded matrix products

The selector chooses uniform execution, 8-bit row and column bins, or 32-bit bins. A group that exceeds the available CRT range goes to a wide accumulator. The other groups can still use integer GEMMs. The rule was frozen using PPE3594 development data before testing on BCSSTK14. The optional segment pass tightens the modulus bound within groups selected by that same rule. [Decision rule and freeze record](results/freeze/PROTOCOL.md) · [Segment algorithm](segmented/README.md)

## Measurements

The GPU timings below were collected on a single NVIDIA A100-SXM4-80GB, with CUDA 12.8.93, driver 595.58.03 and four host BLAS threads. Each timed round ran all four methods in shuffled order. Positive savings mean the selector finished earlier than uniform execution in the same round. The medians apply to within-round differences.

| Complete application | Measured rounds | Median time saved by selector | Rounds faster than uniform |
|---|---:|---:|---:|
| PPE3594, development | 7 | 4,832.66 ms | 7 |
| PPE354, smaller molecule in the same family | 7 | −0.063 ms | 0 |
| BCSSTK14, independent structural solve | 7 | 1.273 ms | 4 |
| BCSSTK14, second process and shuffle seed | 31 | 1.612 ms | 27 |

On PPE3594 the selector chose 32-bit bins for both products. Against fixed 32-bit grouping, its median paired saving was −3.37 ms. BCSSTK14 used 32-bit grouping as well. Its complete-program median saving against fixed 32-bit bins was −1.874 ms in the first process and 0.363 ms in the second. This workload used one structural stiffness matrix and a unit load on its first coordinate. The scientific calculation includes a dense inverse-based certificate. A direct Cholesky solve alone has a different workload. [Seven-round measurements](results/paired-summary.csv) · [31-round measurements](results/replication-bcsstk14/timings.csv) · [NIST matrix description](https://math.nist.gov/MatrixMarket/data/Harwell-Boeing/bcsstruc2/bcsstk14.html)

To regenerate the two venue-sized vector figures of BCSSTK14 paired savings from the wall times, run `python3 runbooks/mixed-width/plot_holdout.py` from the repository root. Python uses the standard library. Figure generation uses pdfLaTeX, TikZ, standalone, Times and Libertine. The script excludes warm-up round zero and writes the editable TeX and PDF files under `build/mixed-width/`. Override the two output directories with `--icml` and `--sc`.

The CPU bound audit ran on a separate x86 host. The five captures in the A100-input table are byte-identical to the operands in the GPU segment experiment. In fixed 32-bit bins, 16 segments reduced logical modular work for the two A100 PPE3594 products by 0.066% and 0.143%. On BCSSTK14 the reduction was 2.969%. The separate archive table covers 67 earlier captures, including four PPE calls reconstructed from eigenvectors saved on an H100 host. Host LAPACK builds can yield different eigenvectors for the same sparse inputs. The two tables identify their operands by SHA-256. [A100-input plans](results/plans/a100-operands.csv) · [Earlier-input plans](results/plans/archived-operands.csv) · [GPU segment timings and output comparisons](results/segment-native/timings.csv) · [GPU capture fingerprints](results/segment-native/manifest.json)

## Reproduce the GPU applications

Run the following Bash commands from the repository root in a new run directory. The workload needs a CUDA toolkit with cuBLAS, a C++17 compiler with Boost headers, Python 3.11 or later, NumPy, SciPy and threadpoolctl. The original application environment used Python 3.12.13, NumPy 1.26.4, SciPy 1.17.1. Use a host with enough memory for multiple dense FP64 matrices of order 3,594. The ELSES fetch script checks the recorded digests of the authors' source matrices. The structural driver checks the compressed NIST source digest. [ELSES sources and hashes](../eigenspectrum/scientific-inputs.json) · [Eigenspectrum application](../eigenspectrum/README.md)

```bash
set -euo pipefail
run=runs/mixed-width-a100
book=runbooks/mixed-width
mkdir -p "$run"
cp -R runbooks/eigenspectrum "$run/eigen"
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 BLIS_NUM_THREADS=4
python3 "$run/eigen/fetch.py"
c++ -std=c++17 -O3 -fPIC -shared -frounding-math -fno-fast-math -ffp-contract=off \
  "$run/eigen/outward.cpp" -o "$run/eigen/outward.so"
nvcc -std=c++17 -O3 -arch=sm_80 -shared -Xcompiler=-fPIC -Isrc/cuda \
  "$run/eigen/certified_gpu.cu" -lcublas -o "$run/eigen/libcertified.so"
for case_id in PPE354 PPE3594; do
  python3 "$run/eigen/experiment.py" "$case_id" --mixed --rounds 7
  python3 "$run/eigen/audit.py" "$case_id"
done
curl -fL https://math.nist.gov/pub/MatrixMarket2/Harwell-Boeing/bcsstruc2/bcsstk14.mtx.gz \
  --output "$run/bcsstk14.mtx.gz"
c++ -std=c++17 -O3 -shared -fPIC -frounding-math -fno-fast-math -ffp-contract=off \
  "$book/linear_certificate.cpp" -o "$run/linear_certificate.so"
common=(--lib "$run/eigen/libcertified.so" --cert "$run/linear_certificate.so" --matrix "$run/bcsstk14.mtx.gz")
python3 "$book/holdout.py" "${common[@]}" --output "$run/bcsstk14" --rounds 7 --seed 81752
python3 "$book/holdout.py" "${common[@]}" --output "$run/replication-bcsstk14" --rounds 31 --seed 81753
python3 "$book/paired_results.py" "$run"
c++ -std=c++17 -O2 -Iinclude "$book/verify_sparse.cpp" -o "$run/verify_sparse"
"$run/verify_sparse" "$run/bcsstk14/inverse-stiffness.bin" "$run/bcsstk14/product.npy" > "$run/bcsstk14/exact-audit.csv"
```

The BCSSTK14 solver computes an approximate solution x and inverse R on the CPU. It certifies the GPU product RA using elementwise rounding enclosures and directed row sums. When the certified infinity norm bound q for I−RA is below one, the solution error satisfies ‖A⁻¹b−x‖∞ ≤ ‖R‖∞ ‖b−Ax‖∞ /(1−q). Full application timing includes the solve, inverse, input preparation, packing, transfers, product, recovery and interval construction. The integer checker independently recomputed all 3,261,636 outputs of RA. PPE products and endpoints were additionally compared word by word on a separate numerical audit pass. [Independent integer audit](results/bcsstk14/exact-audit.csv) · [PPE word comparisons](results/ppe-word-audit)

## Reproduce the segment experiment

The following commands continue in the same shell. The four eigenproblem captures come from the preceding scientific run. Each contains its two dense input arrays and reference witnesses. The BCSSTK14 file was produced by the holdout driver.

```bash
python3 "$book/prepare_eigen.py" "$run/eigen" "$run/native-captures"
python3 "$book/segmented/prepare.py" "$run/segment-source"
nvcc -std=c++17 -O3 -arch=sm_80 -shared -Xcompiler=-fPIC \
  "$run/segment-source/certified_gpu.cu" -lcublas -o "$run/libsegment.so"
inputs=("$run"/native-captures/*.bin "$run/bcsstk14/inverse-stiffness.bin")
python3 "$book/compare_segmented.py" --lib "$run/libsegment.so" --output "$run/segment-native" \
  --rounds 7 "${inputs[@]}"
c++ -std=c++17 -O3 -Iinclude tools/segmented_bound.cpp -o "$run/segmented_bound"
"$run/segmented_bound" --self-test
for f in "${inputs[@]}"; do "$run/segmented_bound" "$f" "$run/bounds/raw" 3; done
python3 "$book/summarize_bounds.py" "$run/bounds"
```

The published segment timing file also contains nine diabetes Gaussian process controls. To replay the full sequence, run the following with a Python environment that provides scikit-learn. The original GP capture used scikit-learn 1.9.1, NumPy 2.5.5 and SciPy 1.18.1 on the capture host. Each fit and prediction records actual operands passed to the DotProduct kernel. The capture script checks that instrumentation preserves the predicted values. [Diabetes data](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_diabetes.html)

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 "$book/prepare_diabetes.py" "$run/diabetes"
python3 "$book/compare_segmented.py" --lib "$run/libsegment.so" --output "$run/segment-full" \
  --rounds 7 "${inputs[@]}" "$run"/diabetes/*.bin
```

Round zero warms up allocations and kernels. The subsequent product timings include both transfers, width scans, group selection, optional segment scans, modulus selection, integer GEMMs or fallback, reconstruction and synchronization. Every output word is checked against the full uniform reference outside the timed interval. The CPU planner records block dimensions, numbers of moduli, fallback outputs and scan times separately. A negative q in its CSV denotes wide accumulation. S=1 uses the actual scaled magnitudes for the entire inner dimension. S=16 uses those magnitudes within 16 aligned segments.

All three application time series, the separate 31-round holdout, GPU segment replays and CPU plan summaries are available for analysis without a GPU. Verify the recorded files with the following commands. [Result files](results)

```bash
(cd runbooks/mixed-width/results/freeze/source && sha256sum -c ../SOURCE.sha256)
(cd runbooks/mixed-width/results && sha256sum -c SHA256SUMS)
```
