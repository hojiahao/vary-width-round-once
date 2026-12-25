#!/usr/bin/env bash
# From the repository root, pass the old sc27-runpod-20261223 archive
# and a new output directory. Requires A100, CUDA and NVIDIA OpenCL.
set -euo pipefail
archive=$(realpath "$1")
mkdir "$2"
out=$(realpath "$2")
driver=runbooks/matched/exgemm
port="$out/modified"
work=$(mktemp -d "$out/work.XXXXXX")
trap 'rm -rf -- "$work"' EXIT

# The archived A100 study also contains a later channel-count ablation.
# Restore only the two headers that differed for the measured peer build.
snapshot="$archive/../sc27-a100-joint-20261225/solver-old"
if [[ -d solver-old ]]; then snapshot=$PWD/solver-old; fi
if [[ -d "$snapshot" ]]; then
    mkdir -p "$work/source/runbooks/matched"
    cp -r src benchmarks include "$work/source/"
    cp "$snapshot"/src/cuda/{gpu_methods,gpu_repeated}.cuh "$work/source/src/cuda/"
    cp -r "$driver" runbooks/matched/{selector_trial.cu,selector_trial.py,paired.cu,paired.py,run_matched.py} \
        "$work/source/runbooks/matched/"
    cd "$work/source"
fi

g++ -std=c++17 -O2 -Iinclude benchmarks/generate_rect.cpp -lmpfr -lgmp -o "$work/generate"
python3 -B "$driver/replay.py" --archive "$archive" --generator "$work/generate" \
    --stage "$port" | tee "$out/witnesses.csv"
cp "$port/square1024.csv" "$archive"/big/square{2048,4096}.csv "$out/"
bash "$port/build.sh" > "$out/build.log" 2>&1
cp -r "$archive/source/expack" "$work/upstream"
cp "$port"/{ref,opencl}.so "$work/upstream/"
flags=(--tile 16 --strict --methods ee4 ee6 ee8 fpe3 fpe4 fpe6 fpe8 superacc)
host=(flock /tmp/measurement.lock python3 -IB)
"${host[@]}" "$port/probe.py" "${flags[@]}" > "$out/probe.log" 2>&1
for variant in strict1024 upstream1024; do
    runner="$port/run.py"
    rounds=11
    if [[ "$variant" == upstream1024 ]]; then
        runner="$work/upstream/run.py"
        rounds=3
    fi
    "${host[@]}" "$runner" "${flags[@]}" --inputs "$port" --manifest "$out/square1024.csv" \
        --output "$out/$variant" --rounds "$rounds" > "$out/$variant.log" 2>&1
done
for n in 2048 4096; do
    manifest="$out/square$n.csv"
    while IFS=, read -r split name m width k dist seed count sha; do
        if [[ "$split" == split ]]; then continue; fi
        input="$work/$name.bin"
        "$work/generate" "$input" "$dist" "$m" "$width" "$k" "$seed" "$count"
        printf '%s  %s\n' "$sha" "$input" | sha256sum --check
        "${host[@]}" "$port/run.py" --tile 16 --strict --methods ee6 ee8 \
            --inputs "$work" --manifest "$manifest" --output "$out/strict_$name" \
            --case "$name" --rounds 5 > "$out/strict_$name.log" 2>&1
        rm -- "$input"
    done < "$manifest"
done
python3 -B "$driver/audit.py" "$archive" "$out" | tee "$out/totals.csv"
