# Saddledome structural vibration spectrum

The full BCSSTK24 and BCSSTM24 pair from NIST defines 3,562 generalized
eigenvalues. The [protocol](PROTOCOL.md) fixes the physical model, inputs,
four GPU policies, timers, numerical checks and independent CPU calculation.
The [manifest](frozen.json) contains the two download URLs, input hashes and
digests of the A100 source and libraries used in the previous trials.

## Recheck the archived CPU records

From the review archive root, run the following command with Python 3.

```sh
python3 -B runbooks/independent-large/check.py runbooks/independent-large/cpu-gv
```

The standard-library checker verifies the inputs, interval and witness counts,
radius summaries, and recomputes all six logical plans from every measured
column width. The complete numerical rerun below also regenerates the spectrum,
intervals and the sampled exact dyadic dot products.

To independently recompute the uniform and mixed arithmetic on the same
prespecified coordinates, use this second standard-library command.

```sh
python3 -B runbooks/independent-large/routes.py runbooks/independent-large/cpu-gv
```

The replay uses the original whole-group maxima to choose the shortest
sufficient prime prefix or the wide path. It decodes binary64 fields, aligns
each vector to its least significant bit and computes centered integer residue
dot products with signed CRT recovery, or a wide integer sum. Both paths round
once to nearest, ties to even. The stored reference uses exact integer ratios
and Python Fraction conversion. The replay models the arithmetic before
filtering and omits CUDA-specific packing, filtering and scheduling.

Both emulated policies agreed bitwise with every integer reference, for
912 comparisons across 456 dots. Uniform used the wide path for all 456.
Mixed used 219 modular and 9 wide dots for orthogonality, then 222 modular
and 6 wide dots for the residual. The modular prefixes used 28, 33, 38, 44
or 53 primes. The per-coordinate results are in route-checks.csv and the
prefix counts are in route-summary.json.

The sample file stores 405 vectors of length 3,562 in little-endian binary64.
Its first 133 vectors are X columns in ascending order of the sampled i values.
The next 136 vectors are lower MX columns in ascending order of sampled j,
followed by the corresponding 136 lower residual columns. The original
coordinates appear in exact-references.csv.

The original CPU run used one BLAS thread, NumPy 2.5.5, SciPy 1.18.1 and
threadpoolctl. It checked 684 sparse and residual enclosures at 228 positions
and recorded 456 correctly rounded dense dot references. All 3,562 mode
intervals enclose at least one eigenvalue, with 3,236 pairwise disjoint
intervals. The radius median was 0.0108503 and the maximum was 0.642925
in the input eigenvalue units.

| CPU gv operands | X width (bits) | Right width (bits) | Uniform wide outputs | 32-bit wide outputs | Mixed choice |
|---|---:|---:|---:|---:|---:|
| Orthogonality | 76–519 | 94–480 | 12,687,844 | 802,172 | 32 |
| Residual | 76–519 | 73–450 | 12,687,844 | 497,104 | 32 |

Each row covers 12,687,844 outputs. The logical wide counts precede the
interval filter. In plans.csv, 55 means the required channel count exceeds
the 54-channel basis. These calculations use CPU gv operands. A different
LAPACK driver or BLAS build may change the eigenvectors, widths and plans.

## Rerun the CPU verification

Use Python 3, NumPy, SciPy, threadpoolctl and a C++17 compiler. The source-only
archive builds the outward rounding library in a temporary directory. The
original archive loads its verified binary when present. Choose a fresh output
directory. For the review archive, use the following paths.

```sh
nice -n 15 python3 -B runbooks/independent-large/preflight.py \
  --archive A5 --inputs runbooks/independent-large/inputs --output runs/saddledome-cpu
python3 -B runbooks/independent-large/check.py runs/saddledome-cpu \
  --inputs runbooks/independent-large/inputs
python3 -B runbooks/independent-large/routes.py runs/saddledome-cpu \
  --inputs runbooks/independent-large/inputs --write
```

In the research workspace, omit both `--archive` and `--inputs` to load
the original A100 implementation under `../data/experiments/results/sc27-a100-20261222`
and the input files in `../data/experiments/results/sc27-independent-large-20261223/inputs`.

## Run the paired A100 measurement

The CPU records contain no GPU performance measurements. Use an A100 and
a host with enough RAM for the dense eigensystem and two product references.
The source-only review archive needs nvcc at /usr/local/cuda/bin/nvcc, a
C++17 compiler, GNU Make and patch. It compiles the pinned fast configuration
and the bundled cuOzBLAS with its final-block correction. Use the following
command from the archive root.

```sh
python3 -B runbooks/independent-large/run.py --archive A5 \
  --inputs runbooks/independent-large/inputs --rebuild-gpu --output runs/saddledome-a100
```

In the research workspace, use the archived A100 binaries with their pinned
hashes by running this command from the code root.

```sh
python3 -B runbooks/independent-large/run.py \
  --output ../data/experiments/results/sc27-independent-large-20261223/gpu-a100
```

The GPU driver records the imported libraries, device, solver and each
individual trial. It reuses the full archived gvd solver and outward bounds,
checks both dense outputs and both endpoint vectors against uniform, reruns
the integer audit, and evaluates a second gvx eigensolver. The paired CSV
files report seven within-round observations per baseline and their medians.
The original audit expects ELSES filenames. The driver supplies temporary
aliases containing the two uncompressed structural matrices for that step.
