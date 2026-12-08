# A100 stage-calibrated plan selection

Run one synthetic microbenchmark before timing the applications. The profiler invokes the same packing kernel, INT8 strided-batched cuBLAS call, Garner recovery kernel, and wide accumulator used by the default full-rectangle execution path. For each of 13 fixed shapes it uses 4, 12, 24 and 48 modulus channels for each of the first three stages and one wide stage. Each stage is warmed up once and timed five times by host wall clock through device completion (845 raw times). Input entries are deterministic uniform binary64 samples on [-1,1]. Dense synthetic packing uses an identity permutation. Sparse inputs and noncontiguous application permutations can have different costs.

Fit a separate nonnegative linear regression to the per-design-point median for each stage. Minimize the sum of squared relative timing errors. Packing uses an intercept and padded element-channel count. GEMM uses an intercept, padded MACs and nominal operand/workspace traffic. Recovery uses an intercept, real outputs and outputs weighted by the actual Garner limb-loop lengths. Wide accumulation uses an intercept, actual dot-product terms and the inner dimension. The coefficients have units of milliseconds per normalized feature. Every fitted model, code hash and raw measurement must be sealed before examining new-application GPU timings.

At run time, count each packed group once with the largest required channel count across partners. Score uniform then 32-bit and 8-bit bins. Choose the lowest predicted time, with uniform preferred on an exact tie. A grouped partition identical to uniform is skipped. Scanning, data transfers and other common costs are omitted from the ranking. Host plan construction, transfers, scanning, actual kernels, reconstruction and allocation all remain inside the costs reported by an application stopwatch. The original mixed selector uses dispatch code -2; -3 invokes the stage-calibrated selector. Only the selection heuristic changes. Both policies dispatch to the same fixed physical plans and certificate checks.

## Reproduction

From the repository root, create dedicated output and build directories. Substitute the path to the CUDA toolkit for nvcc if it is not on PATH.

```sh
mkdir -p build calibration
nvcc -std=c++17 -O3 -arch=sm_80 -Isrc/cuda runbooks/selector-transfer/profile.cu -lcublas -o build/profile
build/profile > calibration/stages.csv
python3 runbooks/selector-transfer/fit_profile.py calibration
nvcc -std=c++17 -O3 -arch=sm_80 -shared -Xcompiler=-fPIC -DOZAKI_ENABLE_TIMED_SELECTOR -Isrc/cuda -Irunbooks/selector-transfer runbooks/eigenspectrum/certified_gpu.cu -lcublas -o build/libcertified.so
export OZAKI_TIME_MODEL="$PWD/calibration/model.txt"
python3 runbooks/selector-transfer/selector-smoke.py build/libcertified.so
```
