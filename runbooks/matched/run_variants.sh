#!/usr/bin/env bash
# Run from a new copy of the archived source with the current candidate
# kernels and drivers overlaid. See the SC27 experiment runbook.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD:$PWD/../py"
export OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OMP_NUM_THREADS=4
export PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
if [[ ! -f stages/01-compLib.py || ! -f tests/test_cuda_variants.cu || -e ../results ]]; then
    echo "Use a freshly staged trial directory with no previous results." >&2
    exit 1
fi
mkdir ../results ../logs ../lib
exec > >(tee ../logs/candidates.log) 2>&1
nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit --format=csv
nvcc=/usr/local/cuda/bin/nvcc
"$nvcc" --version
common=(-std=c++17 -O3 -arch=sm_80 -Xptxas=-v)
lib=(--cudart shared --shared -Xcompiler=-fPIC,-fno-gnu-unique -Xlinker=-Bsymbolic)
hidden=(-Xcompiler=-fvisibility=hidden,-fvisibility-inlines-hidden)
fast=(-DOZAKI_PACK_CHANNELS=4 -DOZAKI_PACK_BARRETT=1
      -DOZAKI_ENABLE_INTERVAL_FILTER -DOZAKI_ENABLE_MERGED_WIDE)
vector=(-DOZAKI_ENABLE_VECTOR_PACK)
buckets=(-DOZAKI_ENABLE_WIDE_BUCKETS)
direct=(-DOZAKI_ENABLE_DIRECT_CRT=1)
joint=("${vector[@]}" "${buckets[@]}" "${direct[@]}")

# Check the actual planner and both aligned and unaligned packing first.
"$nvcc" "${common[@]}" -Isrc/cuda "${fast[@]}" "${joint[@]}" \
    tests/test_cuda_variants.cu -lcublas -o test_variants
./test_variants
python3 stages/01-compLib.py
python3 reproduction/correctness/make_rounding_inputs.py edges > ../results/coverage.csv
manifest="$PWD/runbooks/eigenspectrum/results/artifact-reproduction-a100/a1/inputs.sha256"
(cd edges
 sha256sum -c "$manifest")
python3 reproduction/correctness/large_index.py edges/large.bin
"$nvcc" "${common[@]}" -Isrc/cuda "${fast[@]}" "${joint[@]}" \
    benchmarks/gpu_bench.cu -lcublas -o check_joint
./check_joint 1 ../results/whole.csv --methods=global,group8,group32,auto,auto-mixed \
    --paired-warmup edges/allcr*.bin
./check_joint 1 ../results/panels.csv --methods=global,group8,group32,auto,auto-mixed \
    --paired-warmup --panel-size=128 edges/allcr*.bin
./check_joint 1 ../results/large.csv --methods=global,group32 --paired-warmup edges/large.bin
python3 - <<'PY'
import csv
from pathlib import Path
for name, count in [('whole', 10), ('panels', 10), ('large', 2)]:
    with (Path('../results') / (name + '.csv')).open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == count
    for row in rows:
        expected = 11 if name == 'large' else int(row['m']) * int(row['n'])
        assert int(row['checked']) == expected and int(row['mismatches']) == 0, row
PY

# One change at a time, then all three. Each library has isolated CUDA tables.
"$nvcc" "${common[@]}" "${lib[@]}" "${hidden[@]}" -Ilegacy \
    -DOZAKI_PACK_CHANNELS=1 -DOZAKI_PACK_BARRETT=0 \
    runbooks/matched/paired.cu -lcublas -o legacy.so
variants=()
candidates=()
for name in reference vector buckets direct joint; do
    flags=("${fast[@]}")
    if [[ "$name" != reference ]]; then
        declare -n extra="$name"
        flags+=("${extra[@]}")
        candidates+=(--candidate "$name")
        "$nvcc" "${common[@]}" "${lib[@]}" -Isrc/cuda "${flags[@]}" \
            runbooks/eigenspectrum/certified_gpu.cu -lcublas -o "../lib/$name.so"
    fi
    "$nvcc" "${common[@]}" "${lib[@]}" "${hidden[@]}" -Isrc/cuda "${flags[@]}" \
        runbooks/matched/paired.cu -lcublas -o "$name.so"
    variants+=(--variant "$name=$name.so")
done
chmod u+x generate_rect
python3 stages/02-gen51.py
python3 -u runbooks/matched/paired.py --inputs inputs --base legacy.so \
    "${variants[@]}" --cross-plan reference --output ../results/rectangles
for case in PPE354 PPE3594; do
    python3 -u runbooks/eigenspectrum/paired_filter.py "$case" --inputs . --lib ../lib \
        --nearsum ./libnearsum.so --cross-plan --seed 78014701 "${candidates[@]}" \
        --output "../results/$case"
done
python3 stages/07-scAudit.py
tar xzf boost-deps.tar.gz -C include
g++ -std=c++17 -O3 -fPIC -shared -Iinclude -fopenmp \
    runbooks/locality-transfer/audit.cpp -o libaudit.so
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python3 -u runbooks/locality-transfer/paired_wide.py ../results/fiji "${candidates[@]}"
/usr/local/cuda/bin/nvcc -std=c++17 -O2 -arch=sm_80 -DOZAKI_ENABLE_DIRECT_CRT=1 \
    tests/test_direct_device.cu -o test_direct
./test_direct | tee ../results/direct-device.txt
python3 - <<'PY'
import ctypes
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,'runbooks/eigenspectrum')
import experiment as solver
rows=[]
for name in ('fast','vector','buckets','direct','joint'):
    f=solver.load_gemm('../lib/'+name+'.so')
    for k in (137438,137439):
        for sign in (-1,1):
            x=np.full((1,k),125.,dtype=np.float64)
            z=x*sign
            y=np.full((1,1),np.nan)
            status=f(solver.dp(x),solver.dp(z),1,1,k,32,solver.dp(y),(ctypes.c_uint64*4)())
            if status or y.item()!=sign*15625*k:
                raise ValueError((name,k,sign,status,y))
            rows.append(dict(method=name,k=k,sign=sign,actual=y.item(),expected=sign*15625*k))
Path('../results/candidate-int32.json').write_text(json.dumps(rows,indent=2))
print(len(rows),'signed boundary checks')
PY
python3 -u runbooks/matched/paired.py --inputs inputs --base legacy.so \
    --variant reference=reference.so --variant joint=joint.so --cross-plan joint \
    --output ../results/partition
python3 -Bu runbooks/matched/trace_variants.py
/usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_80 --cudart shared -shared \
    -Xcompiler=-fPIC,-fno-gnu-unique -Xlinker=-Bsymbolic -Isrc/cuda \
    -DOZAKI_ENABLE_INTERVAL_FILTER -DOZAKI_ENABLE_MERGED_WIDE \
    -DOZAKI_PACK_CHANNELS=4 -DOZAKI_PACK_BARRETT=1 \
    -DOZAKI_ENABLE_DIRECT_CRT=1 -DOZAKI_ENABLE_VECTOR_PACK \
    runbooks/eigenspectrum/certified_gpu.cu -lcublas -o ../lib/vector_direct.so
python3 -Bu runbooks/matched/paired_buckets.py
sha256sum src/cuda/*.cuh runbooks/matched/paired.* runbooks/eigenspectrum/paired_filter.py \
    runbooks/locality-transfer/paired_wide.py tests/test_cuda_variants.cu tests/test_direct_device.cu \
    ../results/*/*.csv ../results/*.csv > ../results/checksums.txt
echo 'All candidate trials finished.'
