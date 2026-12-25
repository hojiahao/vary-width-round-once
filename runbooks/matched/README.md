# Matched GPU timings

## A100 joint planner versus the 11 earlier methods

Stage the code and archived inputs on the CPU host. The second argument is
the root of the SC27 experiment archive with its `code/` and `data/` trees.
The staged directory is portable. Only its small source bundle needs to
travel to the GPU host. Run `check` before renting hardware.

```sh
bash runbooks/matched/hybrid_peers/run_joint.sh /tmp/peer212 "$SC27_RESULTS" prepare
bash /tmp/peer212/launch.sh check
```

The CPU check uses g++ (C++17), Boost headers, Python 3.11+, NumPy and SciPy.
It regenerates and checks one input or small suite at a time and discards
the matrices. The 212 archived SHA-256 values bind the operands and 512
exact witnesses per product. Scalar libm for the Fiji trigonometric and
exponential functions reproduces the archived EPYC values on newer NumPy
builds. Any input drift stops the study.

On a single A100 with the CUDA 13.2 development toolkit (including cuBLAS,
cuBLASLt, NVTX and cuSPARSE), GNU make, patch, and the CPU dependencies,
run the following in the transferred directory. Allow 3.89 GiB for inputs
plus compiler scratch. Use `PEER212_SCRATCH` to choose a fresh input folder.
On a host with eight vCPUs and 16 GiB RAM the defaults are four build jobs
(`JOBS`) and four input workers (`PEER212_INPUT_JOBS`). The low-disk CPU
check always uses one worker.

```sh
bash launch.sh
```

The launcher overlaps input generation with compilation. It builds the
archived GEMMul8 3.5.7 and patched cuOzBLAS 1.5a02 and fits the four-stage
model on 845 new observations. To build ahead of time use `bash launch.sh build`.
To reuse a calibration collected on this device with the same kernels, run
`OZAKI_TIME_MODEL=/path/to/model.txt bash launch.sh run`. The model and its
digest are recorded in `results/`. Preserve that directory and run
`bash launch.sh audit` for offline recomputation.

Each case has 11 randomized blocks of all 12 methods in one process. Each
call has an immediate warm-up. The timed interval covers dispatch, planning,
execution and synchronization. Each output is checked bitwise against
uniform execution, plus the independent witnesses. The new `auto-joint`
arm uses the same planner and arithmetic flags as the six-device study.
The original fixed hybrid remains an independent control. The audit checks
the input identities, shuffled order, dispatch and medians across 27,984
calls. In `results/trial/comparison.csv`, all-case time and pass counts show
the speed–accuracy tradeoff. Paired ratios use only the products matching
both checks in every round for that competitor. A ratio above one favors
`auto-joint`. Prior runs can still be replayed with
`python3 -IB runbooks/matched/hybrid_peers/audit.py /path/to/joint51`.

## Original 51 rectangles

The [manifest](matched-inputs.csv) fixes the shapes, distributions, RNG seeds, 512 reference coordinates per input, and SHA-256 digests for 51 matrices. The generator stores both operands and the reference outputs in the hashed file. Regeneration uses C++ standard-library random distributions. A different implementation can yield different bytes. The runner checks every digest before recording a time.

After building the CPU generator and the CUDA benchmark, run the following from the repository root. Use a fresh output directory on each host. One split is materialized in temporary storage at a time.

```sh
python3 runbooks/matched/run_matched.py run \
  --generator build/generate_rect --benchmark build-gpu/gpu_bench \
  --scratch runs/scratch --output runs/matched
python3 runbooks/matched/run_matched.py summarize \
  runs/matched/rect-v1.csv runs/matched/rect-v2.csv runs/matched/rect-shape-test.csv \
  --output runs/summary
python3 -m runbooks.matched.compare --run H100 runs/summary/rounds.csv \
  --output runs/device-summary.csv
```

Each input has 11 paired repetitions with all four methods. The validator requires a positive elapsed time, the expected four methods, the full set of repetitions, and agreement at the recorded reference coordinates. Family totals sum the per-input median times. To compare several devices or processes, repeat `--run MODEL ROUNDS_CSV` for each raw timing CSV. Equal labels group independent runs on the same GPU model. Compare the output columns with the [archived six-device table](six-device-display.csv).

## Width-density experiment

The [24-case plan](../../docs/width-sweep-plan.csv) varies the density and arrangement of wide rows and columns. The separate [width manifest](inputs-width.csv) records the input and witness digests. The following command runs all 24 cases on the selected device and checks the regenerated operands. Omitting `--gpu-bench` regenerates and checks the inputs on the CPU.

```sh
python3 tools/run_width_study.py --gpu-bench build-gpu/gpu_bench \
  --expect-inputs runbooks/matched/inputs-width.csv --out runs/width
```

## Selector ablation on A100

`python3 runbooks/matched/ablate.py` replays five variants of the selector on 51 held-out inputs. The [input table](a100-ablation-inputs.csv) records the row/column cost features, observed choice, and measured median times for uniform execution and fixed 8-bit grouping. Each variant changes one decision term. The final column reports the sum of medians of the chosen endpoints, in milliseconds.

## Matched B200 and B300 experiments

These two replays use Python 3 with SQLite support. Run from the project root.

```sh
python3 -B runbooks/matched/blackwell_audit.py experiments/results/timings/b200-20261225 runs/audit-b200
python3 -B runbooks/matched/blackwell_audit.py experiments/results/timings/b300-20261225 runs/audit-b300
```

Each device has 845 independent stage calibration measurements. To build the
two extra policies, enable both `OZAKI_ENABLE_CUDA` and
`OZAKI_ENABLE_ADAPTIVE_SELECTOR` with CMake. Set `OZAKI_TIME_MODEL` to the
corresponding `calibration/model.txt` before invoking the benchmark. For the
recorded optimized builds, the CUDA definitions were `OZAKI_PACK_CHANNELS=4`,
`OZAKI_PACK_BARRETT=1`, `OZAKI_ENABLE_INTERVAL_FILTER`,
`OZAKI_ENABLE_MERGED_WIDE`, `OZAKI_ENABLE_VECTOR_PACK`,
`OZAKI_ENABLE_WIDE_BUCKETS` and `OZAKI_ENABLE_DIRECT_CRT=1`.
The B200 build targeted sm_100 and the B300 build targeted sm_103.
The extra B300 compatibility runs target sm_100.

The forward and reverse files report 11 paired rounds each. The second
run reversed the input order and the initial method order before shuffling.
The paired file pools the 22 observations for each input and method.
Sum the per-input medians for a suite total. The best fixed time in each
row uses hindsight. The planner optimizes one axis with the other fixed
and compares both sweep orders. Each timed call checks 512 exact witnesses.

The compact SQLite exports retain kernel names, timestamps and NVTX ranges.
Stage sums on the six largest inputs use five profiled rounds per input.
The B200 had 90,450 MiB allocated at entry and 0% reported utilization.
Both devices were single rentals. The two polymer products use fixed
eigenvectors within a run and compare all output bits against uniform
execution. Their times include transfers and exclude the eigensolve.
