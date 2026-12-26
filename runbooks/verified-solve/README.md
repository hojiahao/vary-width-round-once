# Threaded verified linear solve

## Paired CPU and GPU run on one host

Use a fresh build directory and Linux x86-64 with a current Python 3.10+
including the tarfile data filter, CMake, g++, OpenMP, util-linux,
nvcc and cuBLAS. Put the three pinned source files linked below in
INPUTS using the names cxsc-2-5-4.tar.gz, bcsstk10.tar.gz and bcsstk24.mtx.gz.
For offline installation also place the scipy-openblas32 0.3.30.0.8
manylinux2014 x86-64 wheel there. Both build entry points verify the
wheel and extract its shared libraries offline. If it is absent, a fresh
build uses pip to obtain OpenBLAS. MODEL is the calibration file for the GPU being
tested, generated as in [the joint protocol](../selector-transfer/joint-protocol.md).
Run from this directory. The example targets an A100.

~~~sh
python3 -B paired.py build INPUTS BUILD --sm 80 --jobs 8
python3 -B paired.py run BUILD OUTPUT --model MODEL --rounds 4
python3 -B paired.py check OUTPUT
~~~

The host selects one logical CPU per available physical core using the
process affinity and Linux SMT topology. The visible cgroup CPU quota
and the pinned OpenBLAS limit of 64 workers cap the default. The optional
--threads flag can reduce the count. Inspect OUTPUT/protocol.json and
lscpu.txt before describing a result as full-core. The manifest records
the affinity by core, selected CPUs, visible devices, driver and hashes
of the model, binaries and matrices. Repeating the run command with the
same settings skips verified, completed matrices and restarts any interrupted
matrix. Use a fresh output directory for a new configuration.

Each matrix gets one warm-up pair followed by four timed pairs by default.
The first timed pair runs CPU then GPU, and the order alternates. Both
calls form their own OpenBLAS inverse and run the same C-XSC LinSolve
refinement and inclusion checks. Only the construction of the interval
matrix I−RA differs. The CPU uses the sparse-column algorithm below. The
GPU uses the joint planner, exact Garner reconstruction with reciprocal
reduction, and directed rounding of the full residual. The wide fallback
adds the diagonal unit before extracting either bound. The nearest-only
shortcuts are disabled. The planning coefficients come from the common
GEMM calibration, so they approximate the cost of the two-output epilogue.

The timer covers LinSolve, including packing host data, allocations, host
planning, device transfers, GPU work and conversion back to C-XSC intervals.
Both inverse and certificate matrices are retained until the paired check,
with their release outside the timer. The online check compares all inverse
entries, both certificate endpoints and both solution endpoints bit for bit.
Any difference fails the run. Each binary record stores the CPU and GPU
solution intervals as four little-endian doubles per unknown. The offline
check reads those intervals, checks the recorded comparison counts and
recomputes the summary. Speedups are medians of within-pair time ratios.

## Optional 8192-unknown scaling case

Use a separate output directory for a generated 3-D Poisson problem.
The grid has 32 by 16 by 16 interior points, unit spacing, zero Dirichlet
boundary conditions and a unit source at the first point. The negative
Laplacian has diagonal 6, coefficient −1 for each interior axial neighbor
and 54,784 nonzero entries. The fixed Matrix Market digest covers the 31,488
lower-triangular entries, including the diagonal. This sparse stencil
provides a controlled scaling test alongside the two measured stiffness
systems. The CPU certificate needs at most seven products per entry.

First run the CPU feasibility check with the same pinned sources. The small
grid has 64 unknowns. The second command runs two solves at full size on a
large-memory CPU host. Set WORKERS to the allocated physical core count
within the CPU quota and the 64-worker OpenBLAS limit.

~~~sh
python3 -B build.py INPUTS/cxsc-2-5-4.tar.gz CPU_BUILD --jobs 4
python3 -B poisson.py CPU_BUILD/compare SMOKE --threads 1 --smoke
python3 -B poisson.py CPU_BUILD/compare CPU_OUTPUT --threads WORKERS
~~~

Use the paired BUILD from above and the target GPU's calibration for the
timed comparison. CPU and GPU-assisted solves share the host, inversion
method and thread count. The paired run retains both sets of inverses and
certificates, together requiring 3 GiB at order 8192. The input, solver
temporaries and transfer buffers use additional memory. Reserve at least
16 GiB of available host memory for the run.

~~~sh
python3 -B paired.py run BUILD POISSON_OUTPUT --poisson8192 --model MODEL --rounds 4
python3 -B paired.py check POISSON_OUTPUT
~~~

Every saved solution must have strictly positive lower bounds, as expected
for this connected Dirichlet problem. The replay also applies the stencil
to the saved intervals in exact rational arithmetic and checks that the
result encloses the right hand side in every row. This is a necessary
consistency check. LinSolve's inclusion test supplies the certificate.
Use only timings from the paired run to compute speedups.

## Historical CPU-only replay

The offline check uses Python 3.10+ and the adjacent `paired/` directory in the review archive. It reads all saved binary64 solution intervals, checks their order, width and intersection with the first warm-up enclosure, verifies status and worker counts and recomputes three-run medians. It also checks the recorded mismatch counts for the independent archived certificate replay. It requires no network or CUDA.

```sh
python3 -IB check.py
```

In a source checkout, supply the results path as the argument to `check.py`. The script checks the published two configurations in their measured order, two threads then one.

## Timed work

We solve the stiffness systems BCSSTK10 and BCSSTK24 with right hand side e1. Our variant of C-XSC 2.5.4 LinSolve uses the library's MatInvAprx with OpenBLAS LU and inversion, and a parallel certificate. For each column of A it records every nonzero entry. Each OpenMP worker has a private C-XSC dotprecision accumulator and produces both tight endpoints of I−RA after including the diagonal unit. For finite inputs exact-zero products leave this sum unchanged. Extraction is included in certificate time. LinSolve retains its original residual refinement, inclusion iteration and success criterion. A separate replay uses the older MatInv inverse with all original dense certificate endpoints as a bitwise reference. The LAPACK inverse used in the timed solves can differ from that reference.

Each configuration has one warm-up (rep −1), then three complete timed calls. Input parsing, writing endpoints and post-run checks are outside the timer. Times are elapsed milliseconds. Stage medians can come from different calls. The shared x86 VM exposes one core with two logical CPUs. Runs are sequential and subject to competing load. Interpret these as feasibility and enclosure checks. The earlier GPU solve used a different inverse, host and workload.

## Full rerun

Use Linux x86-64, Python 3.12+ with pip, CMake, GCC with OpenMP and the public C-XSC 2.5.4 source archive. The recorded compiler was GCC 15.2. The build script checks the tarball hash, builds the required library subset and installs the pinned scipy-openblas32 0.3.30.0.8 wheel in the build directory. The OpenBLAS runtime version is 0.3.30. The pinned sources are [C-XSC](https://www2.math.uni-wuppertal.de/wrswt/xsc/cxsc/cxsc-2-5-4.tar.gz), [BCSSTK10](https://www.cise.ufl.edu/research/sparse/MM/HB/bcsstk10.tar.gz) and [BCSSTK24](https://math.nist.gov/pub/MatrixMarket2/Harwell-Boeing/bcsstruc3/bcsstk24.mtx.gz).

```sh
curl -fL https://www2.math.uni-wuppertal.de/wrswt/xsc/cxsc/cxsc-2-5-4.tar.gz -o cxsc-2-5-4.tar.gz
python3 build.py cxsc-2-5-4.tar.gz build --jobs 2
python3 prepare.py build/compare inputs
python3 -B run.py build/compare inputs/bcsstk10.txt ../../runbooks/independent-large/inputs/bcsstk24.mtx.gz inputs/bcsstk10 rerun --threads 2 1 --rounds 3
python3 -IB check.py rerun
```

In a source checkout, download the linked NIST input and substitute its path for the archive-relative BCSSTK24 path. The smaller input and its reference capture are generated from the checked SuiteSparse archive by `prepare.py`, which also accepts an existing `inputs/bcsstk10.tar.gz`. The reference record contains three uint32 dimensions, row-major R then transposed A as binary64, and a separate file of interleaved lower and upper endpoints. All raw encodings use little-endian byte order. Repeating on a multi-core host uses `--threads` with the allocated worker counts. The run script also computes a fresh summary for that configuration.
