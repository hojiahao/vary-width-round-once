# Complete application timings against cuOzBLAS NearSum on A100

The same CUDA process ran five policies for each application. One warmup round initialized buffers and handles. The next seven rounds randomized the five policies within each round. All five used the same host-resident inputs, four OpenBLAS threads, solver, interval verifier and host-to-device and device-to-host transfers. The GPU was one A100-SXM4-80GB, paired with an Intel Xeon Platinum 8350C. The system used CUDA 12.8.93 and driver 570.195.03.

| Application | Uniform (ms) | Fixed 8 (ms) | Fixed 32 (ms) | Automatic (ms) | NearSum (ms) | Paired time saved by automatic vs NearSum |
|---|---:|---:|---:|---:|---:|---:|
| PPE354 | 26.254 | 31.572 | 26.854 | 26.296 | 27.191 | 0.958 ms (3.52%) |
| PPE3594 | 10156.415 | 10183.517 | 5304.786 | 5286.692 | 6327.220 | 1044.099 ms (16.51%) |
| BCSSTK14 | 213.420 | 215.452 | 213.354 | 213.508 | 250.707 | 37.457 ms (14.92%) |

Each method column reports the median elapsed time from the start of the CPU solve through interval verification. Input-file loading, process startup and the independent audit took place outside that interval. Savings and percentages are medians of seven within-round differences and relative differences. Across all three inputs, the automatic policy finished ahead of NearSum in each round. For PPE3594 the automatic and fixed-32 policies had similar times. For BCSSTK14 the uniform policy took 213.420 ms, so this input supports a comparison between the two implementations but provides little evidence of savings from grouping. The measurements cover one process per input on this device. The NearSum comparison uses the documented 8 GiB workspace, FP64 splitting, batched GEMM and the bundled final-block stride fix applied to the cuOzBLAS source. NearSum's adapter clears the output before each call because the upstream epilogue reads the previous output even at zero beta. Both backends reuse buffers and transfer the complete inputs and result on each call.

The original timing CSVs include the trial order, elapsed times by phase, chosen widths, output digests, and bitwise comparison counts. All five methods returned identical dense products and interval endpoints in all 120 observations, including warmups. The two PPE audits independently checked 456 dense dot products each and used exact rationals to check the final scalar enclosures for all eigenvalues. The structural audit independently checked all 3,261,636 product entries. Its verifier was statically compiled from the repository's C++ source on a host with Boost headers and run on the benchmark machine after timing. [PPE354 records](run/eigen/PPE354-timings.csv) · [PPE3594 records](run/eigen/PPE3594-timings.csv) · [BCSSTK14 records](run/bcsstk14/timings.csv) · [Structural audit](run/bcsstk14/exact-audit.csv)

To reproduce the summary and the 21 paired time differences with Python's standard library, run the following commands from this directory.

```sh
python3 analysis/verify_and_summarize.py
sha256sum -c SHA256SUMS
```

To rerun the GPU application and independent audits, use the repository revision in `run/source-commit.txt` and the build and input instructions. The raw records include the second eigensolver's interval checks, operand hashes and binary fingerprints. Host library paths in the environment records are shortened to file names. [GPU run instructions](../../README.md) · [Input manifest](../../scientific-inputs.json) · [Per-round savings](analysis/seconds-saved-per-round.csv) · [Machine-readable summary](analysis/verified-summary.json)
