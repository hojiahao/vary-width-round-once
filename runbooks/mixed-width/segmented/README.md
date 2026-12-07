# GPU experiment for the segment certificate

The existing frozen mixed selector chooses its row and column groups using the original width bound. The optional second pass computes an exact magnitude bound for those same groups and may reduce each rectangle's certified modulus count. Policy `-2` uses the original certificate. Policy `-4` uses one exact amplitude maximum per group for the full inner dimension, and `-3` uses 16 balanced segments (or the inner dimension when smaller). Comparing one segment with 16 measures the additional effect of aligning bounds at corresponding inner positions.

For segment `s`, the GPU finds the largest absolute binary64 value in each row. Using its original whole-row power-of-two scale converts that value exactly to an integer. The host takes the maximum of those integers across the group's rows and repeats this for the right operand. If the scaled maxima are `A_s,B_s` and the segment length is `n_s`, each absolute dot product in the rectangle is at most `sum_s n_s A_s B_s`. The planner accepts the shortest CRT prefix whose modulus product is strictly greater than twice this sum and requires the original INT32 accumulation guard. Excess capacity uses the existing exact wide fallback. The packing, product kernels, reconstruction and single final rounding are those of the frozen backend.

Regenerate in a fresh directory and compile for A100, starting from the repository root:

```sh
python3 runbooks/mixed-width/segmented/prepare.py /tmp/ozaki-segment-source
cd /tmp/ozaki-segment-source
nvcc -std=c++17 -O3 -arch=sm_80 -shared -Xcompiler=-fPIC certified_gpu.cu -lcublas -o libsegment.so
```

Use the eigenspectrum `run_certified` C ABI for every policy. Paired measurements include bulk input transfers, both scans, copies of the segment maxima and scales, plan construction, all GPU arithmetic, result transfer and final synchronization. Independently compare every output bit against the uniform reference. External power or timing readings for the application-level solver must have their own timing windows.

The standalone C++17 regression can run on a CPU with Boost headers. It compares modulus counts against arbitrary-precision integers for 50,000 seeded signed-width and capacity cases, including empty contributions, strict capacity equality and overflowing exact bounds.

```sh
c++ -std=c++17 -O1 runbooks/mixed-width/segmented/test_segment_host.cpp -o /tmp/test-segment-host
/tmp/test-segment-host
```
