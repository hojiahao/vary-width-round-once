# Matched external GEMM checks

Run from the repository root. Set `prior` to the archived
`data/experiments/results/sc27-runpod-20261223` directory and `saved` to
its sibling `sc27-a100-exgemm-20261225`. The original OpenCL code, NVIDIA
launcher, generator manifests and witness counts are pinned by this archive.

## ExGEMM

```sh
python3 -B runbooks/matched/exgemm/audit.py "$prior" "$saved"
bash runbooks/matched/exgemm/reproduce.sh "$prior" /tmp/new-exgemm-run
```

The audit is CPU-only. The rerun needs Python 3.11+, g++, Boost, MPFR, CUDA
and the NVIDIA OpenCL ICD on an A100. For a standalone CPU diagnosis run
`replay.py --archive "$prior" --generator /path/to/generate_rect`. It feeds
each exact dot product's accumulator to both finalizers. The local port
replaces only the upstream OpenCL `Round` routine. It preserves the original
finite accumulator range. Report this as a modified comparison build.

At order 1024, eight kernel settings receive three upstream and eleven
modified rounds. At 2048 and 4096, the two fastest modified families from
the initial screen (EE6 and EE8) receive five rounds. Each method has an
untimed warmup before every timed launch. Synchronized host time excludes
uploads, output reset, JIT compilation and verification. Each row compares
every output against the uniform path and 1024 entries against independent
exact dot products. The reported peer total uses the fastest passing
modified median per input. The SC27 comparator is the fixed `auto_hist`
policy. Each process shuffles methods using seed 47219.

## EmuGEMM A1

Download the published [A1 artifact](https://zenodo.org/records/22249416).
The H100/H200 (SM90) and B200 (SM100) captures use the unmodified A1 extension
with Python 3.12, PyTorch 2.8.0+cu129 and the CUDA 13.2.86 compiler.
SHA-256 of `EmuGEMM-A1.zip` is
`45d0aa51c5a35f16f9f5f697d68ec4873a5469973d3f7bbe51bb1b7cfa6bbb42`.
Point `emu` at the extracted `EmuGEMM-A1/EmuGEMM` directory using an
absolute path. Set `archive` to the corresponding `sc27-h100-emugemm-20261225`,
`sc27-h200-emugemm-20261225` or `sc27-b200-emugemm-20261225` directory. The first command checks the
input hashes, reference build, seeded launch sequence and all 594 timing
and bit-comparison records for that device. Use a fresh output directory
when collecting new timings. The reference build uses the same two older
headers as the A100 comparison.

```bash
python3 -IB runbooks/matched/summarize_emu.py "$prior" "$archive"
work=$(mktemp -d)
export PYTHONPATH="$emu"
export EG_JIT_CACHE_DIR="$work/cache"
(
    cd "$emu"
    cp -r third-party/cutlass/include/{cute,cutlass} emu_gemm/include/
    python3 setup.py build_ext --inplace
)
snapshot="$prior/../sc27-a100-joint-20261225/solver-old"
if [[ -d solver-old ]]; then snapshot="$PWD/solver-old"; fi
cp -r src include benchmarks "$work/"
cp "$snapshot"/src/cuda/{gpu_methods,gpu_repeated}.cuh "$work/src/cuda/"
g++ -std=c++17 -O2 -Iinclude benchmarks/generate_rect.cpp -lmpfr -lgmp -o "$work/generate"
nvcc -std=c++17 -O3 -arch=native --cudart shared --shared \
    -Xcompiler=-fPIC,-fno-gnu-unique -Xlinker=-Bsymbolic -Xlinker=-z -Xlinker=defs \
    -I"$work/src/cuda" -Irunbooks/matched -DOZAKI_PACK_CHANNELS=4 -DOZAKI_PACK_BARRETT=1 \
    -DOZAKI_ENABLE_INTERVAL_FILTER -DOZAKI_ENABLE_MERGED_WIDE -DOZAKI_ENABLE_VECTOR_PACK \
    -DOZAKI_ENABLE_WIDE_BUCKETS -DOZAKI_ENABLE_DIRECT_CRT=1 \
    -DOZAKI_ENABLE_HISTOGRAM_SELECTOR -DOZAKI_ENABLE_PLANNER_TIMING \
    "$prior/source/expack/ref.cu" -lcublas -o "$work/ref.so"
for n in 1024 2048 4096; do
    flock /tmp/measurement.lock python3 -B runbooks/matched/emu_peer.py --emu-root "$emu" \
        --manifest "$prior/big/square$n.csv" --inputs "$work" --generator "$work/generate" \
        --lib "$work/ref.so" --output "emu-results/$n" --rounds 11 --channels 8 12 15
done
```

The H100 capture also warmed the three JIT specializations in parallel with
`warm.py` before serial timing. Every timed call has its own warm-up on all
three devices. The adapter checks the output of the timed fused scale/slice, serial
INT8 residue products and fused merge. Use `--native-only` in place of
`--emu-root "$emu"` to check the comparison pipeline on an A100 with a
PyTorch FP64 control. Only the control ran in the A100 archive.
For each matrix, take the median of 11 synchronized resident timings.
Sum these nine medians and count each matrix once for the bit comparison.
Each entry of the complete result is compared to the uniform path.
The 1,024 sampled exact dot products per matrix supply an independent check.
A bit mismatch measures disagreement with rounding the exact dot once.
It does not measure the magnitude of the error. The measured B200 had
another allocation present, so comparisons are paired within a device.
