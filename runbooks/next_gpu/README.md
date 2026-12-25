# Staged GPU experiments

Prepare the next runs on a CPU machine. Each archive contains its own launcher,
source manifest and offline audit. The A100 archive also contains the pinned
library inputs and the two C-XSC matrices. Keep these bundles with the experiment
archive. The repository stores the scripts.

## Prepare

Use Python 3.11 or newer on Linux. Point SC27_RESULTS at the archive with its
code, data and extra directories. Download the x86-64 manylinux2014 wheel once
on the staging host, then prepare all three bundles.

~~~sh
python3 -m pip download -d wheels --only-binary=:all: --no-deps scipy-openblas32==0.3.30.0.8
python3 -B runbooks/next_gpu/prepare.py ready --assets "$SC27_RESULTS" --wheels wheels
~~~

To prepare only the dispatch and scaling experiments, run
`python3 -B runbooks/next_gpu/prepare.py ready --profiles b300 dual`.
The short check verifies staged sources and manifests. For a full CPU regeneration
of all 212 inputs, extract the A100 bundle and run
`bash sc27-a100/peers/launch.sh check`. This check uses Boost, g++, NumPy and SciPy.
It discards the generated products after verifying their hashes.

## Hosts

Use a Linux x86-64 CUDA 13.2 development image with nvcc, cuBLAS, cuBLASLt,
cuSPARSE and NVTX headers, Python 3.12 with NumPy and SciPy, g++, Boost headers,
GNU make, CMake, patch, util-linux, GNU coreutils, Bash, tar and gzip.
The working disk figures exclude the image. Host memory means available RAM
within the container limit.

| Bundle | Hardware | Work |
|---|---|---|
| a100 | One A100-SXM4 80 GB, several physical CPU cores, 36 GiB free host RAM, 8 GiB disk | 212 products, repeated-input gate, strided views, C-XSC, single-card panels |
| b300 | One B300, 8 GiB host RAM, 4 GiB disk | Same joint partition with stock and tuned INT8 dispatch |
| dual | Two matching 80 GB A100s or H100s in one host, 36 GiB free host RAM, 1 GiB disk | 16K and 32K single versus dual, including host transfers |

The A100 CPU control uses the physical cores available to the container, subject
to its CPU quota and the OpenBLAS worker limit. Confirm the actual allocation
in `results/solve/protocol.json`. The A100 launcher overlaps CPU builds and
input generation, then runs timing jobs serially with one calibration file.
Set JOBS and PEER212_INPUT_JOBS to adjust CPU parallelism. Both default to four.

## Run and retrieve

Transfer one archive and the adjacent checksum to the host. In a fresh working
directory run the following for A100. Substitute b300 or dual for the other runs.
Expose one GPU for single-card runs and two for dual.

~~~sh
sha256sum -c sc27-a100.tar.gz.sha256
tar xzf sc27-a100.tar.gz
bash sc27-a100/run.sh run
~~~

The final message identifies the results archive and its checksum. Copy both
back. Extract the original source archive and the result into a fresh directory
on the CPU host and replay the audit. The commands below assume the results
archive is in the current directory.

~~~sh
sha256sum -c sc27-a100-results.tar.gz.sha256
tar xzf sc27-a100-results.tar.gz -C sc27-a100
bash sc27-a100/run.sh audit
~~~

The launcher verifies each input, preserves partial logs and refuses to
overwrite a sealed result. If a trial stops mid-measurement, retain the
partial directory and restart that trial in a fresh directory. The paired
solver can resume verified matrices on the same host with the same build.
See [paired solves](../verified-solve/), [matched timings](../matched/)
and [scaling and panel controls](../multi-gpu/).

## Scaling and the wide-product fix on one A100 host

Use the archived A100 tarball from December 25 as the input source.
Keep it alongside the new dual archive. Stage only the dual profile to
preserve the original tarball and its hash.

~~~sh
python3 -B runbooks/next_gpu/prepare.py ready --profiles dual --assets "$SC27_RESULTS"
~~~

On the same host with two matching A100-SXM4 80 GB devices, allow 8 GiB
of working disk, 36 GiB of free host RAM and Python 3.12. In the directory
with both tarballs and checksums, run

~~~sh
sha256sum -c sc27-a100.tar.gz.sha256 sc27-dual.tar.gz.sha256
tar xzf sc27-dual.tar.gz
CUDA_VISIBLE_DEVICES=0,1 bash sc27-dual/run.sh paired
~~~

Input generation and compilation run concurrently. The 16K and 32K timing
pairs use the corrected planner and a fresh fit on device 0. After scaling,
the 212-input study runs on device 0 with the original A100 calibration held
fixed. Only the planner header changes between the two adaptive builds.
Each of 11 randomized blocks compares uniform, fixed 32-bit, the original
planner and the repaired planner against one common uniform output and 512
integer witnesses per input. Report the entire suite first, then isolate
Fiji 100 km and the other three Fiji scales. The earlier external-method
comparison remains a distinct trial. The normal dual audit replays both
studies from the dual archive and returned results.

## Interpretation

- The 212-product comparison includes the new joint planner and eleven controls.
  The table reports all-input time and separately compares each competitor on
  the subset where it matched the full uniform output and the exact witnesses.
- On the original 51 products the repeated-input gate runs three warm pilot pairs,
  then locks either the joint plan or certified local repair. Every subsequent
  block times the two controls and a fresh execution of the selected route.
  Setup and pilot wall times are separate from the eleven evaluation rounds.
- On B300, pilot timings choose between the standard call and up to eight
  cuBLASLt candidates per packed layout, using a 32 MiB workspace cap. The
  comparison freezes the dispatch before measuring eleven pairs. The audit
  checks that the partition, channel counts and outputs agree. Review the six
  previously identified 4096 × 1024 × 4096 cases and the other 45 separately.
  A plan rank of −1 records that the standard call was retained.
- The dual run partitions output rows. Report resident compute and the full
  upload, compute and gather interval separately. The single-card experiment
  varies panel size at 8K, 16K and 32K.
