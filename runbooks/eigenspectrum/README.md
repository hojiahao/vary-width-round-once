# End-to-end electronic eigenspectrum

This experiment solves each symmetric definite generalized eigenproblem on the CPU, then verifies the computed eigensystem with outward-rounded sparse operations and two correctly rounded dense GPU products. The two ELSES Hamiltonian/overlap matrix pairs are identified by URL, immutable source revision and SHA-256 in the [input manifest](scientific-inputs.json). The [protocol](protocol.md) specifies the four policies, warmup, seven paired rounds, timed stages and numerical checks.

On a Linux CUDA host, install NumPy, SciPy and threadpoolctl. The following commands run from the repository root. Use a fresh run directory for each process. Choose an SM target supported by the installed toolkit and GPU. The example uses H100.

```sh
mkdir -p runs
cp -R runbooks/eigenspectrum runs/eigen
c++ -std=c++17 -O3 -fPIC -shared -frounding-math -fno-fast-math -ffp-contract=off \
  runs/eigen/outward.cpp -o runs/eigen/outward.so
nvcc -std=c++17 -O3 -arch=sm_90 -shared -Xcompiler=-fPIC -Isrc/cuda \
  runs/eigen/certified_gpu.cu -lcublas -o runs/eigen/libcertified.so
python3 runs/eigen/fetch.py
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 BLIS_NUM_THREADS=4
python3 runs/eigen/experiment.py PPE354
python3 runs/eigen/experiment.py PPE3594
python3 runs/eigen/summarize.py PPE354 PPE3594
python3 runs/eigen/audit.py PPE354
python3 runs/eigen/audit.py PPE3594
```

Each case writes the full per-round timings, plan choices, interval endpoints and operand checksums. In `summary.csv`, `total_ms` includes the CPU solve and GPU verification. `verify_ms` covers the verifier. Median time saved is computed from within-round differences.

Use `experiment.py PPE3594 --mixed` in a fresh run directory to compare the mixed-plan selector with uniform execution and fixed 8- and 32-bit bins. C callers can request this selector with policy `-2`; the selected physical bin width is returned in `stats[0]`. The standalone GPU benchmark accepts `--methods=global,group8,group32,auto-mixed`.


## Full-application cuOzBLAS comparison

The completed A100 comparison includes the original timings, numerical audits, and a CPU-only script that reproduces the paired savings. [A100 results](results/nearsum-a100/README.md)

The optional NearSum backend plugs into the same applications, transfers both inputs and the FP64 result on every call, and reuses its 8 GiB workspace after warmup. It compares cuOzBLAS to the uniform, fixed 8-bit, fixed 32-bit and frozen mixed policies in the same process. Build and run from the repository root on a CUDA host with Boost multiprecision headers for the independent C++ audit. Use a new run directory to preserve earlier timing series.

```bash
set -euo pipefail
run=$(mktemp -d -p . nearsum-apps.XXXXXXXX)
cp -R runbooks/eigenspectrum "$run/eigen"
export CUDA_PATH=/usr/local/cuda CUDA_ARCH=sm_80
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 BLIS_NUM_THREADS=4
python3 -m threadpoolctl -i numpy scipy.linalg
bash runbooks/eigenspectrum/nearsum/build.sh "$run/backend"
"$CUDA_PATH/bin/nvcc" -std=c++17 -O3 -arch="$CUDA_ARCH" -shared -Xcompiler=-fPIC \
  -Isrc/cuda "$run/eigen/certified_gpu.cu" -lcublas -o "$run/eigen/libcertified.so"
c++ -std=c++17 -O3 -fPIC -shared -frounding-math -fno-fast-math -ffp-contract=off \
  "$run/eigen/outward.cpp" -o "$run/eigen/outward.so"
python3 "$run/eigen/fetch.py"
nvidia-smi -q > "$run/gpu-before.txt"
"$CUDA_PATH/bin/nvcc" --version > "$run/cuda-version.txt"
for case in PPE354 PPE3594; do
  python3 "$run/eigen/experiment.py" "$case" --mixed --rounds 7 --nearsum-lib "$run/backend/libnearsum.so"
  python3 "$run/eigen/audit.py" "$case"
done
book=runbooks/mixed-width
curl -fL https://math.nist.gov/pub/MatrixMarket2/Harwell-Boeing/bcsstruc2/bcsstk14.mtx.gz \
  --output "$run/bcsstk14.mtx.gz"
c++ -std=c++17 -O3 -shared -fPIC -frounding-math -fno-fast-math -ffp-contract=off \
  "$book/linear_certificate.cpp" -o "$run/linear_certificate.so"
python3 "$book/holdout.py" --lib "$run/eigen/libcertified.so" --cert "$run/linear_certificate.so" \
  --matrix "$run/bcsstk14.mtx.gz" --output "$run/bcsstk14" --rounds 7 --seed 81752 \
  --nearsum-lib "$run/backend/libnearsum.so"
c++ -std=c++17 -O2 -Iinclude "$book/verify_sparse.cpp" -o "$run/verify_sparse"
"$run/verify_sparse" "$run/bcsstk14/inverse-stiffness.bin" "$run/bcsstk14/product.npy" > "$run/bcsstk14/exact-audit.csv"
python3 "$book/paired_results.py" "$run"
nvidia-smi -q > "$run/gpu-after.txt"
(cd "$run" && find . -type f ! -name SHA256SUMS.run -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS.run)
```

The bundled MIT-licensed upstream archive is cuOzBLAS 1.5 alpha 02. The build checks the archive and the published tail-block correction against their recorded SHA-256 digests, applies the patch in a temporary build tree and links a separate library. It uses FP64 splitting, batched GEMM and NearSum with fast mode disabled. The source archive includes its upstream copyright and [license](nearsum/LICENSE.cuOzBLAS). [RIKEN distribution](https://www.r-ccs.riken.jp/labs/lpnctrt/projects/ozblas/)

For comparable full-solve timings, inspect the BLAS libraries loaded by NumPy and SciPy before running the trials. The published runs used a threaded OpenBLAS with four threads. Ubuntu 24.04 can install SciPy with a single-threaded reference BLAS. On the clean replication image, installing `libopenblas-pthread-dev` and starting a new Python process supplied the threaded implementation. The experiment records the actual BLAS libraries in its environment files.

From the repository root, run `python3 runbooks/eigenspectrum/check_sc_table7.py` to print the four-policy medians and five-policy savings from their respective raw logs. The latter pair each baseline (uniform or NearSum) and the mixed selector within each measured round before taking median savings for the product stage and the complete solve. To compare the three five-policy rows with a separate LaTeX file, add `--tex /path/to/table.tex`. For the eigenproblems the product stage sums both products in each round.

Round zero warms both implementations. Every subsequent round shuffles all five policies. The same CPU solver, host-side preparations, enclosure algorithms, inputs and outputs apply to all policies. The comparison checks every dense product and both interval endpoints bitwise against uniform execution outside the timers. The independent integer audit additionally checks the full structural product. The `nearsum` method has no bin width and records zero in the chosen-bin column. `paired-summary.csv` includes paired savings against NearSum for full-application and combined product time. Each run directory contains its input digests, raw timings, binary fingerprints and compiler/device information.
