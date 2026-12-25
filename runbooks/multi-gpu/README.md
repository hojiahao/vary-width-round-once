# One-node strong scaling

Compare one GPU with two matching GPUs on the **same** once-rounded product.
Each worker receives contiguous rows of A and all of Bᵀ. It evaluates complete
dots, preserving the existing 4096-panel `automatic_joint` path. There is no
split-K reduction or peer-to-peer requirement. Each stripe is planned locally.
Both workers use the same model calibrated once on logical device 0.

## Run

Use a Linux x86-64 host with exactly two visible GPUs of the same model. For
the full study allocate two 80 GB A100 or H100 cards, at least two host cores
and 36 GiB of free host RAM (including the container limit). The CUDA program
checks device identities and free memory against the dense arrays, the
maximum 54-channel panel buffers, and 2 GiB of headroom. GPU 0 retains the
workspaces for both the full and split calls. Peak host matrix storage is
32 GiB. Inputs and outputs stay in memory.

The build uses Bash, GNU coreutils, g++/OpenMP, Boost headers, Python 3,
NumPy, SciPy, nvidia-smi, CUDA 13.x with nvcc and cuBLAS. Run from the project
root. Each command needs its own empty or new result directory. The CPU check
requires only Bash, coreutils, g++ and Boost.

~~~bash
bash runbooks/multi-gpu/run.sh /tmp/stripe-check --cpu-check
CUDA_VISIBLE_DEVICES=0,1 bash runbooks/multi-gpu/run.sh /workspace/results/strong-scaling
python3 runbooks/multi-gpu/summarize.py /workspace/results/strong-scaling
~~~

The default run includes an odd 65×65 smoke case, followed by 16,384 and
32,768. For just the GPU smoke case, append `--smoke`. CPU mode checks the
input digest, integer witnesses, odd and even partitions and detection of an
off-sample one-bit error. It produces no GPU timings.

## Protocol and outputs

* `cases.csv` fixes dimensions, seeds, paired repetitions and SHA-256 of
  the complete `benchmarks/generate_rect.cpp` plain-case stream. The large
  digests match the archived six-device project's single-GPU cases. Refuse a
  mismatched generator or standard library before timing.
* Each order has one untimed pair. Alternate the first configuration by
  repetition, starting with one GPU. Compare all N² returned binary64 values
  bitwise after **every** pair. Check 1,024 predetermined coordinates of
  each output against independently accumulated and once-rounded integer
  dot products. Only verified pairs are flushed to `N/timing.csv`.
* Both modes use pageable host memory. `upload_ms` includes the extra Bᵀ
  copy for two GPUs, `product_ms` includes the width scan, host planning,
  encoding, GEMM, recovery and exact fallback, and `gather_ms` ends once
  all rows reach host memory. Phase boundaries synchronize every worker.
  `total_ms` spans the first upload through the final gather. Exclude setup,
  allocation, output poisoning, input generation and correctness checks.
* `summary.csv` reports per-phase medians, effective product TFLOP/s using
  2N³ operations, and the **median of paired single/dual time ratios** for
  both product and total. Two-GPU efficiency is that ratio divided by two.
  The full summary uses five 16K pairs and three 32K pairs. Keep the smoke
  case separate. All records represent a single host and a single seed per
  order. GPU selection, extra transfers and local planning affect scaling.
* Retain the complete result directory with source hashes, build flags,
  topology, per-device free memory, calibration and raw timings. From the
  source root, use `sha256sum -c /workspace/results/strong-scaling/source.sha256`
  to match the saved run to its sources.

## Memory during the paired study

Each `N/memory.csv` has one row per device. The program samples free device
memory after allocating both engines and the shared dense buffers, then after
each synchronized warm-up in single, dual order. The snapshots reuse the
existing warm-up pair and fall outside all timed intervals.

* `single_dense_bytes` and `dual_dense_bytes` give the standalone storage
  for A, Bᵀ and C on each device. A worker with R rows needs `8 N (N + 2 R)`
  bytes. The unused device needs zero in single-card mode. The paired run
  reserves the larger of these two amounts as `shared_trial_dense_bytes`.
  At 32K the standalone requirements are 24 and 0 GiB for one card, or
  16 GiB per card for two. The trial keeps 24 and 16 GiB allocated.
* `single_increment_bytes` and `dual_increment_bytes` measure the signed
  decline in free space across each warm-up. GPU 0 retains the full plan
  while warming its split plan. `both_retained_bytes` sums both increments
  relative to the pre-warm-up allocation. These device-wide changes include
  library workspaces and any concurrent allocations or frees. Standalone
  peak usage cannot be inferred from these snapshots.

## Optional single-GPU panel study

Run independently on logical GPU 0. This uses the same generator, planner,
calibration, 1,024 integer witnesses per product and whole-output bit checks.
The 65-order smoke check precedes 7, 5 and 3 alternating pairs for 8K, 16K
and 32K. One 80 GB card and 36 GiB available host RAM suffice.

~~~bash
CUDA_VISIBLE_DEVICES=0 bash runbooks/multi-gpu/panels.sh /workspace/results/panel-budget
python3 runbooks/multi-gpu/summarize.py /workspace/results/panel-budget
~~~

The two panel caps are 2,048 and 4,096. Inputs stay on the GPU. Each
measurement creates and warms its own engine, times a second product from
the width scan through synchronized output, copies back the result, then
frees that engine. Only one workspace is resident. The timing excludes engine
setup, warm-up, transfers and validation. A paired time ratio above one
means the smaller panel ran more slowly.

For these three square orders the dense matrices take `24 N²` bytes. Reserving
all 54 channels bounds the two int8 packs and one int32 residue tensor by
`54 (2 P N + 4 P²)` bytes for panel cap P. At 32K these scratch bounds are
7.594 and 16.875 GiB respectively. Width metadata and vendor allocations are
additional. Each raw row includes pre-construction and post-warm-up free
memory snapshots for the whole device. Other allocations can affect these
snapshots, so use the analytical bounds for the panel comparison.
