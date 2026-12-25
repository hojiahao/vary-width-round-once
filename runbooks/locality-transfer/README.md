# Local width grouping on ECG and seismic data

The first experiment compares twelve ways to compute six dense products.
The follow-up tests a rounding filter on four diffusion scales. Each
method receives the same binary64 inputs. A timing qualifies for an
equal-accuracy comparison on a product only if **every output bit** agrees
with an exact dot product rounded once to binary64, ties to even, in every
round. Agreement applies to that product. It gives no guarantee on other
inputs.

## Verify the archived results on CPU

Run commands from the checkout root or the extracted `SC27-locality-transfer/`
directory. In the extracted directory, first run `sha256sum -c SHA256SUMS`.
The following commands use Python 3.10 and its standard library. They check
the paired rounds, output digests, mismatch counts and scientific readouts,
then regenerate the comparison table and both summaries from the raw records.

```bash
study=runbooks/locality-transfer
python3 -B "$study/summarize.py" "$study/results/measurements" summary.csv --tex table11.tex
cmp summary.csv "$study/results/summary.csv"
python3 -B "$study/filter_summary.py" "$study/results" filter-summary.csv --tex table11-filter.tex
cmp filter-summary.csv "$study/results/filter-study/summary.csv"
```

The two LaTeX fragments form the upper and lower panels of the ECG and seismic diffusion table.
To regenerate Figure 10, append `--figure figure10.pdf` to the
`filter_summary.py` command. This step requires pdfLaTeX with TikZ,
standalone and the Libertine fonts. Lines span the observed paired
ratios, and symbols mark their medians.

For both summaries, values above one in the paired ratio column favor the
denominator. The first summary divides uniform time by the row method's time.
The follow-up divides the row method's time by filtered calibrated time.
Each ratio is computed within a round before taking the median.

## Data and products

- **ECG.** The [SciPy excerpt](https://docs.scipy.org/doc/scipy/reference/generated/scipy.datasets.electrocardiogram.html)
  of [MIT-BIH record 208](https://doi.org/10.13026/C2F305) contains 108,000
  MLII samples at 360 Hz. Each column of H is a window of the trace. Compute
  the uncentered lag Gram matrix H Hᵀ with 720 samples per window and a
  180-sample hop, then 1,440 samples and a 90-sample hop. The two H shapes
  are 720 × 597 and 1,440 × 1,185. Subtract 1,024 from the ADC readings and
  divide by 200 for mV. Repeating both products in offset-corrected ADC
  counts tests sensitivity to numerical representation on the same trace.
- **Fiji.** Use the 1,000 earthquakes in [R datasets::quakes](https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/quakes.html).
  Convert latitude, longitude and depth to Cartesian coordinates at radius
  6,371 km minus depth. For each pair at chord distance d, including self
  pairs, assign weight exp(−d²/(2σ²)). Normalize each row to obtain P and
  compute P² at σ = 100 km and 200 km. Both products are 1,000 × 1,000.

Use a fresh build environment for reruns.
Copy `ecg.dat` and `quakes.csv` from `../data/locality-transfer/inputs/` to
`inputs/` or fetch them with the following commands. The generators check
both source files against their recorded SHA-256 digests.

```bash
mkdir -p inputs
curl -fL https://raw.githubusercontent.com/scipy/dataset-ecg/e35b2263c86aff8f8a3aa7c3eb3d90f2b07c70d2/ecg.dat -o inputs/ecg.dat
curl -fL https://cdn.jsdelivr.net/gh/vincentarelbundock/Rdatasets@master/csv/datasets/quakes.csv -o inputs/quakes.csv
sha256sum -c - <<'EOF'
f20ad3365fb9b7f845d0e5c48b6fe67081377ee466c3a220b7f69f35c8958baf  inputs/ecg.dat
d674b6fb1a18dd004d44a987713f8d44b1ebe0a206f18a5f505e169c7f683926  inputs/quakes.csv
EOF
```

## Build and run

For a new checkout, fetch the upstream comparators at the revisions below.
The adapter and build script verify the original source hashes before use.

```bash
study=runbooks/locality-transfer
gemmul=d8d390125964c7f1c60d5f1e0e5d9656e5614852
ozfp=dacafe6a7d34c2af0da45e7c9f4d8b9aa616af0f
curl -fL "https://codeload.github.com/RIKEN-RCCS/GEMMul8/tar.gz/$gemmul" -o "$study/gemmul/GEMMul8-3.5.7.tar.gz"
for file in LICENSE kernel/g17_fp4mod2_dgemm/dgemm_ii.py kernel/g20_int8_engine/dgemm_int8.py kernel/g21_crt_light/crt_light.py
do
  curl -fL --create-dirs "https://raw.githubusercontent.com/FP4-is-All-you-Need/Oz-FP4/$ozfp/$file" -o "$study/ozfp/upstream/$file"
done
```

The recorded run used one NVIDIA A100-SXM4 80 GB, driver 570.195.03,
CUDA toolkit 12.6, Ubuntu 22.04, Python 3.10.12 with development headers,
GCC with OpenMP, Boost 1.74 headers, Make and patch. The PyTorch wheel
reported 2.6.0+cu124. Keep the GPU free of concurrent workloads.

```bash
python3 -m pip install --target pylibs numpy==2.2.6 scipy==1.15.3 threadpoolctl==3.6.0
python3 -m pip install --target pytorch torch==2.6.0 triton==3.2.0
export PYTHONPATH="$PWD/pylibs:$PWD/pytorch:$PWD/runbooks/locality-transfer"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export OZAKI_TIME_MODEL="$PWD/runbooks/selector-transfer/results/a100/calibration/model.txt"
export PATH="/usr/local/cuda/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"

nvcc -std=c++17 -O3 -arch=sm_80 -shared -Xcompiler=-fPIC \
  -DOZAKI_ENABLE_TIMED_SELECTOR -Isrc/cuda -Irunbooks/selector-transfer \
  runbooks/eigenspectrum/certified_gpu.cu -lcublas -o libcalibrated.so
bash runbooks/eigenspectrum/nearsum/build.sh .
bash runbooks/locality-transfer/gemmul/build.sh
c++ -O2 runbooks/locality-transfer/gemmul/check.cpp -Lrunbooks/locality-transfer/gemmul \
  -lgemmul -Wl,-rpath,'$ORIGIN/runbooks/locality-transfer/gemmul' -o check-gemmul
./check-gemmul
g++ -O3 -std=c++17 -shared -fPIC -fopenmp -Iinclude \
  runbooks/locality-transfer/audit.cpp -o libaudit.so

python3 runbooks/locality-transfer/workloads.py inputs exact
cmp exact/inputs.json runbooks/locality-transfer/results/measurements/inputs.json
python3 -u runbooks/locality-transfer/benchmark.py exact measurements --seed 885017 --rounds 21
python3 runbooks/locality-transfer/layout.py exact measurements/layout.csv
cmp measurements/layout.csv runbooks/locality-transfer/results/measurements/layout.csv
python3 -u runbooks/locality-transfer/application.py inputs measurements
python3 runbooks/locality-transfer/summarize.py measurements rerun.csv --tex rerun.tex
```

Use a fresh destination for each timing run. Compare `exact/inputs.json`
against the [recorded input and reference hashes](results/measurements/inputs.json)
before comparing timings across machines. Numerical differences in kernel
construction can change the binary64 operands.

## Methods and timing

- `uniform`, `bins8` and `bins32` use a global width or local 8-bit and
  32-bit bins. `mixed` and `calibrated` choose among those plans using
  the mixed-width score and the [frozen A100 timing model](../selector-transfer/results/a100/calibration/model.txt).
  The CSV records the actual choice in `bin`, with 0 denoting global width.
- `nearsum` uses cuOzBLAS 1.5 alpha 02 with the [tail-block correction](../eigenspectrum/nearsum/final-block-stride.patch)
  and an 8 GiB resident workspace.
- `g15fast`, `g15accurate`, `g20fast` and `g20accurate` use the 15- and
  20-modulus INT8 modes of [GEMMul8 3.5.7](https://github.com/RIKEN-RCCS/GEMMul8/tree/d8d390125964c7f1c60d5f1e0e5d9656e5614852).
  The [build script](gemmul/build.sh) verifies the bundled archive and
  disables unused cuBLASLt entry points for CUDA 12.6. The adapter calls
  the ordinary cuBLAS interface with double inputs and output.
- `ozfp` runs the [Oz-FP4 authors' INT8 control](ozfp/README.md) with 19
  moduli and direct CRT. `ozfp_ldexp` substitutes CUDA libdevice scaling
  for PyTorch scaling. Both use the same shared-exponent conversion scheme.
  The timing includes device padding and cropping. Report these modes
  separately. Both exercise INT8 instructions on the A100.

For each product, the driver shuffles the methods within each round.
Rounds −1 and 0 warm up the libraries and workspaces. Rounds 1–21 give
1,512 timed calls across the six products. The host timer starts with
contiguous A and Bᵀ and ends when C is back in host memory. It includes
transfers, per-call planning, packing, arithmetic and reconstruction.
Input generation, exact reference construction and validation run outside
the timer. Pair methods by product and round.

The [CPU audit](audit.cpp) accumulates exact products in signed 128-bit
exponent bins, combines them with arbitrary-precision integers and rounds
once. It defines an exact zero as +0. The generator independently checks
16 dots per product with Python fractions. At the end of each round the
driver compares all outputs bitwise, including signed zeros, and checks for
changes across rounds. The six reference matrices contain 7,184,000 entries.

The [raw CSV](results/measurements/timings.csv) retains every timing
in nanoseconds, method order, mismatch count and output digest, including
failed comparisons. The [metadata](results/measurements/metadata.json)
include library hashes and counts of input entries changed during Oz-FP4
conversion. The latter counts describe input conversion only. Use the CSV
`mismatches` field to determine output agreement.

## From rectangles to scientific readouts

[Layout counts](results/measurements/layout.csv) use each row's occupied
binary exponent span, the actual maximum width per bin and the product of
the 54 moduli. Every rectangle whose exactness bound reaches the modulus
product uses the wide path. At 100 km all 289 rectangles in 32-bit bins
take that path. At 200 km, 19 of 25 rectangles do, with 444,292 outputs.
The other six cover 555,708 outputs. These counts describe the plan before
any per-output filtering.

The [application trial](results/measurements/applications.csv) starts with
the trace in mV or the earthquake catalog in host memory. It times window
construction, the product and the eigensolve for the ECG. The readout is
the fraction of lag energy carried by the leading eigenvalue. For Fiji it
times distance construction, normalization, the product and expected
squared displacement in km² from each hypocenter. It records a digest of
the full vector and the scalar statistic in hexadecimal. Only methods
matching the exact product in every preceding round participate. Each
case uses one warm-up and seven measured rounds with randomized order
(seed 810341) and one BLAS thread. File reads and output checks are untimed.

## Rounding filter follow-up

Compile the second library alongside the original one. Both use the same
frozen plan costs. The filter works on wide rectangles only. It encloses
each exact dot with directed product residuals and compensated addition.
The wide accumulator recomputes every output for which the bounds fail to
round to a common finite nonzero value. The timed calls include both steps.

```bash
nvcc -std=c++17 -O3 -arch=sm_80 -shared -Xcompiler=-fPIC \
  -DOZAKI_ENABLE_TIMED_SELECTOR -DOZAKI_ENABLE_INTERVAL_FILTER \
  -Isrc/cuda -Irunbooks/selector-transfer runbooks/eigenspectrum/certified_gpu.cu \
  -lcublas -o libfiltered.so
python3 -u runbooks/locality-transfer/filter_trial.py inputs exact filter-study
python3 runbooks/locality-transfer/filter_summary.py . rerun-filter.csv
```

The [stress check](filter_trial.py) compares three filtered plans against
the integer reference on 31,955 coordinates across five inner dimensions.
Cases include ties, cancellation, intermediate overflow and signed underflow.
The [paired trial](results/filter-study/paired.csv) reuses the 100 and
200 km inputs and references, then computes independent exact references
for 150 and 250 km on the same catalog. Each scale compares the three
plans with and without filtering, NearSum and both 20-modulus GEMMul8 modes.
Use rounds 1–21 for product timing and 1–7 for application timing (seed
204271). The summary script checks [input and reference digests](results/filter-study/meta.json)
and scientific readouts against the original trial at both shared scales.
Compare the measured plans within this follow-up when attributing changes
to the filter.

## Profile wide accumulation and launch costs

After building both libraries, generate separate traces with NVIDIA Nsight
Systems (recorded version 2024.5.1.113). Use a clean output directory name
for each capture. The script loads the matrices from `exact/` and performs
two warm-ups per plan and scale before enabling capture.

```bash
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop --export=sqlite \
  -o oldtrace python3 runbooks/locality-transfer/trace_gpu.py libcalibrated.so
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop --export=sqlite \
  -o filteredtrace python3 runbooks/locality-transfer/trace_gpu.py libfiltered.so
python3 runbooks/locality-transfer/profile_summary.py oldtrace.sqlite
python3 runbooks/locality-transfer/profile_summary.py filteredtrace.sqlite
```

Each [original](results/oldtrace.csv) and [filtered](results/filteredtrace.csv)
CSV contains 30 NVTX ranges across two scales, three plans and five rounds.
The columns give nanoseconds spent in the host call, wide kernels, filter
kernels, other kernels and host API calls that launch wide kernels. Host
launches can overlap device execution. Use the unprofiled paired trials
for speedups. The recorded traces serve to attribute cost.

## Package the supplement

The package script includes the CUDA and CPU sources, frozen timing model,
third-party source archives and licenses, runbooks, raw CSV records,
metadata, summaries and a file-by-file SHA-256 manifest. Fetch the two
public inputs using the commands above. The local research archive
retains device logs and raw profiler databases separately.

```bash
python3 runbooks/locality-transfer/package.py
cd ../data/locality-transfer
sha256sum -c SC27-locality-transfer.zip.sha256
unzip SC27-locality-transfer.zip
cd SC27-locality-transfer
sha256sum -c SHA256SUMS
```
