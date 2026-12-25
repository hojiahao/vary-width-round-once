# Width planning and certified execution

Run from the source root with Python 3.11+, CUDA 13.2, cuBLAS, Boost headers, NumPy and SciPy.
For CPU-only recomputation, pass the directory holding planning.csv and whole.csv.

~~~sh
python3 runbooks/selector-transfer/summarize_joint.py "$results"
~~~

The archive retains the source files, inputs.csv, hot-inputs.csv, timing CSVs,
calibration, compiler and hardware records. Run a new study in an empty
working copy. Leave the archived records read-only. Set SM for the device
(80 for A100, 90 for H100/H200, 100 for B200, 103 for B300, 120 for RTX PRO
6000 Blackwell). Generate the rectangles with the archived make.py and
inputs.csv. It verifies all 51 SHA-256 values. Build and run with

~~~sh
mkdir -p cases results/calibration large wide
g++ -std=c++17 -Iinclude -O3 benchmarks/generate_rect.cpp -o gen
python3 make.py
flags=(-std=c++17 -O3 -arch=sm_$SM -Isrc/cuda -Irunbooks/selector-transfer
  -DOZAKI_ENABLE_ADAPTIVE_SELECTOR -DOZAKI_ENABLE_DIRECT_CRT=1
  -DOZAKI_GARNER_RECIPROCAL=1 -DOZAKI_TILED_WIDE=1
  -DOZAKI_ENABLE_MERGED_WIDE -DOZAKI_ENABLE_INTERVAL_FILTER
  -DOZAKI_ENABLE_VECTOR_PACK -DOZAKI_PACK_BARRETT=1 -DOZAKI_PACK_CHANNELS=4)
nvcc "${flags[@]}" benchmarks/gpu_bench.cu -lcublas -o bench
nvcc "${flags[@]}" runbooks/selector-transfer/profile.cu -lcublas -o profile
nvcc "${flags[@]}" tests/test_joint_device.cu -lcublas -o verify
./profile >results/calibration/stages.csv
python3 runbooks/selector-transfer/fit_profile.py results/calibration
export OZAKI_TIME_MODEL="$PWD/results/calibration/model.txt"
./bench 11 results/planning.csv --methods=global,group32,auto-dp,auto-joint,auto-prefix,auto-repair cases/*.bin 2>results/planning.log
./verify cases/*.bin >results/whole.csv
./bench 11 results/overlap.csv --methods=auto-joint --overlap-pack cases/*.bin
~~~

Use the measured model for a fresh test. For replay of a specific planner,
use its archived model.txt. Run each process with exclusive access to the
measurement window. The paired test shuffles methods within each input and
round, using one untimed warm-up. Sum the per-input medians. With
--paired-warmup an extra warm-up precedes every measurement. The repair
policy tests each eligible rectangle during warm-up, including exact repair,
then reuses its chosen channel count only on repeated products. Report the
pilot total separately. A prefix is shared only across multiple all-modular
rectangles. The two-stream option overlaps operand encoding. For the six
largest inputs use --channel-batch=54, 8, 4 and 1 with seven rounds each,
then reverse the order of both the caps and the inputs. A cap of one
issues individual GEMMs. The cap of 54 fits the entire basis.

The four recovery controls toggle OZAKI_GARNER_RECIPROCAL and
OZAKI_ENABLE_DIRECT_CRT independently. Use --methods=auto-joint with
seven rounds. The wide-only comparison toggles OZAKI_TILED_WIDE on the
three captures below. The two orders are separate processes.

## Additional input generation

~~~sh
./gen odd.bin rowscaled 73 51 173 31245 3723
./gen large/plain8192.bin plain 8192 8192 8192 826310 1024
./gen large/rowscaled8192.bin rowscaled 8192 8192 8192 826311 1024
./gen large/plain16384.bin plain 16384 16384 16384 826312 1024
./gen large/plain32768.bin plain 32768 32768 32768 826313 1024
./bench 7 results/large8192.csv --methods=global,group32,auto-joint,auto-repair large/*8192.bin
./bench 5 results/large16384.csv --methods=global,group32,auto-joint --panel-size=4096 large/plain16384.bin
./bench 3 results/large32768.csv --methods=global,group32,auto-joint --panel-size=4096 large/plain32768.bin
~~~

~~~python
import random
import struct
from fractions import Fraction
from pathlib import Path

for m, n, k in [(128, 128, 512), (317, 149, 997), (384, 384, 256)]:
    rng = random.Random(1971 + k)
    values = [rng.randrange(-15, 16) * 2.**rng.choice([-210, 0, 220])
              for _ in range((m + n) * k)]
    with Path('wide', f'wide{m}.bin').open('wb') as stream:
        stream.write(struct.pack('<4I', m, n, k, 128))
        stream.write(struct.pack('<%dd' % len(values), *values))
        for i in rng.sample(range(m * n), 128):
            x, y = i // n * k, (m + i % n) * k
            dot = sum((Fraction(u) * Fraction(v) for u, v in
                       zip(values[x:x+k], values[y:y+k])), Fraction())
            stream.write(struct.pack('<Qd', i, float(dot)))
~~~

The A100 full audit used ./verify odd.bin wide/*.bin cases/*.bin large/*8192.bin.
Each output is checked against uniform execution for joint, prefix, three
forced shorter prefixes and concurrent packing. Separately, integer witnesses
check the uniform result. For the larger panel runs, each timed call checks
only its 1,024 predetermined dots. Hash the regenerated inputs before replay.
