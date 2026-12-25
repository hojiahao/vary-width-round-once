# GPU eigensystem and certificate

The full numerical path uses cuSOLVER Dsygvd for the symmetric-definite
generalized eigenproblem, followed by directed sparse enclosures, two
correctly rounded dense products and outward interval endpoints on the GPU.
The CPU handles orchestration, including the existing width planner.
The two input pairs are frozen by [the ELSES manifest](scientific-inputs.json).

## Timed comparison

One process per size runs one warm-up per policy, then seven paired rounds in
randomized order with seed 81751. Wall time starts before CSR upload and
ends after the certificate download. It includes GPU CSR expansion, the solve,
the sparse enclosure, both products, host plan selection and interval bounds.
Allocation of persistent workspace, input parsing, full audit downloads,
hashing, CPU checks and file I/O are outside the timed region. Code 0 denotes
uniform execution, 8 and 32 denote fixed widths, and -5 denotes a nonuniform
joint plan. The selected plan is recorded separately for each product.

The primary measurements use identical optimized kernels across all methods
and a frozen A100 stage model. The pilot used only the two base defines below
and the earlier A100 stage model. Both the calibration and the kernel build
changed between series. Compare policies *within* a series. The earlier
LAPACK experiment also produces different eigenvectors, hence different width
histograms.

| Input | Uniform (ms) | Fixed 32 (ms) | Auto-joint (ms) | Uniform / joint | Fixed 32 / joint |
|---|---:|---:|---:|---:|---:|
| PPE354 | 6.753 | 7.185 | 6.972 | 0.966× | 1.030× |
| PPE3594 | 3008.250 | 334.406 | 330.659 | 9.098× | 1.010× |

Times are medians. Speedups are medians of within-round ratios.
On PPE354 auto-joint selected uniform for both calls and paid the extra
planning cost in every round. On PPE3594 auto-joint chose nonuniform cuts
for both calls and beat both controls in all seven rounds. Fixed 32 already
captures most of the improvement. According to the [width audit](results/gpu-a100/PPE3594-plans.csv),
uniform sends all 12,916,836 outputs per product down the wide path, which
includes the interval filter in this build. Fixed 32 reduces these counts
to 400,309 and 274,694. These counts describe eligibility before filtering.
Each case represents one scientific input with repeated timing measurements.

## Recompute from logs

Run `python3 runbooks/eigenspectrum/summarize_gpu.py` from the repository
root with Python 3.9 or newer. The [recorded results](results/gpu-a100)
contain the primary series in `tuned/`, the exploratory series in `pilot/`,
and a single set of matching certificates, checks and witnesses. Each series
has 24 rows per case. The checker compares the two product digests with the
audit, verifies the three methods and the measured stage totals per round,
and computes the paired ratios. The shared eigenvectors are reproducible
from the inputs with the recorded stack. Their separate archive is identified
by `vectors.sha256`.

## Rerun on an A100

Use a new working directory. The original run used CUDA 13.2.86, sm_80,
NumPy 2.5.5, SciPy 1.18.1 and threadpoolctl. Start at the repository root.
The host verifier requires directed rounding, with contraction disabled.
The [header digests](results/gpu-a100/headers.sha256) use the original
run directory prefix `/tmp/sc27/`. For a source-identical build, use the
archived `gpu_methods.cuh` and `gpu_repeated.cuh` from
`sc27-a100-joint-20261225/solver-old/src/cuda/` in a scratch copy of
`src/cuda/`. The subsequent header change adds an optional forced channel
count to the repeated-repair policy. This benchmark calls only uniform,
group32 and auto-joint.

```bash
set -euo pipefail
book=runbooks/eigenspectrum
work=$(mktemp -d)
cp "$book"/{experiment.py,gpu_experiment.py,gpu_eigensystem.cu,scientific-inputs.json,fetch.py,audit.py} "$work/"
cp "$book"/results/gpu-a100/tuned/model.txt "$work/"
export OZAKI_TIME_MODEL="$work/model.txt"
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
c++ -std=c++17 -O3 -fPIC -shared -frounding-math -fno-fast-math -ffp-contract=off \
  "$book/outward.cpp" -o "$work/outward.so"
nvcc -std=c++17 -O3 -arch=sm_80 -shared -Xcompiler=-fPIC -Isrc/cuda \
  "$book/certified_gpu.cu" -lcublas -o "$work/libcertified.so"
nvcc -std=c++17 -O3 -arch=sm_80 -shared -Xcompiler=-fPIC \
  -Isrc/cuda -Irunbooks/selector-transfer \
  -DOZAKI_ENABLE_ADAPTIVE_SELECTOR -DOZAKI_ENABLE_DIRECT_CRT=1 \
  -DOZAKI_GARNER_RECIPROCAL=1 -DOZAKI_TILED_WIDE=1 -DOZAKI_ENABLE_MERGED_WIDE \
  -DOZAKI_ENABLE_VECTOR_PACK -DOZAKI_PACK_BARRETT=1 -DOZAKI_PACK_CHANNELS=4 \
  -DOZAKI_ENABLE_INTERVAL_FILTER "$work/gpu_eigensystem.cu" \
  -lcusolver -lcublas -o "$work/libeigen.so"
cd "$work"
python3 fetch.py
for case in PPE354 PPE3594
do
  flock /tmp/measurement.lock python3 gpu_experiment.py "$case" --rounds 7
  python3 audit.py "$case"
done
```

For the pilot use `pilot/model.txt` and omit the three lines starting with
the Garner, vector packing and interval filter defines. Keep the source path
on the command line.

## Numerical checks

On the initial uniform run, the driver replays the directed sparse products
and the interval propagation with `outward.cpp` on the very same GPU
eigenvectors. It checks both dense products against the separately compiled
uniform implementation. It hashes every subsequent pair of products,
eigenvectors and all eight certificate vectors. The independent rational
audit checks 456 exact dense dots and 684 sparse and residual quantities per
case plus every scalar radius and endpoint. The certificates separate all
353 and 3,593 adjacent pairs, respectively.

A separate CPU eigensolver supplies an untimed diagnostic. The following
command, run inside the work directory, reproduces the cross-check recorded
in the two `*-second-eigensolver.json` files. All 3,948 CPU estimates fell
inside the GPU enclosures.

```bash
python3 - <<'PY'
import numpy as np
from scipy.io import mmread
from scipy.linalg import eigh
for case in ('PPE354', 'PPE3594'):
    a, b = [mmread(f'ELSES_MATRIX_{case}_{s}.mtx').toarray() for s in 'AB']
    values = eigh(a, b, eigvals_only=True, driver='gvx')
    e = np.load(case+'-endpoints.npz')
    inside = (e['lower'] <= values) & (values <= e['upper'])
    print(case, inside.sum(), len(values), np.max(abs(values-e['values'])))
PY
```
