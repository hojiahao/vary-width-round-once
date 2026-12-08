#!/usr/bin/env bash
# Build the two application dependencies and fetch the exact two SDPLIB inputs.
set -euo pipefail
study_dir=${1:?absolute study root containing repo}
src="$study_dir/sdp-external"
mkdir -p "$src" "$study_dir/build"
checkout() {
    local url=$1 target=$2 revision=$3
    if [[ ! -d "$target/.git" ]]; then
        git init -q "$target"
        git -C "$target" remote add origin "$url"
    fi
    git -C "$target" fetch -q --depth 1 origin "$revision"
    git -C "$target" checkout -q --detach FETCH_HEAD
    [[ $(git -C "$target" rev-parse HEAD) == "$revision" ]]
}
checkout https://github.com/coin-or/Csdp.git "$src/csdp-source" 0dcf187a159c365b6d4e4e0ed5849f7b706da408
checkout https://github.com/vsdp/SDPLIB.git "$src/sdplib-release" fa11b45c1d8c896a6abad2648d5dad46d8ecefaa
mkdir -p "$src/sdplib"
cp "$src/sdplib-release/data/"{mcp100,mcp250-1}.dat-s "$src/sdplib/"
cp "$src/sdplib-release/LICENSE" "$src/sdplib/"
export CFLAGS="-m64 -O2 -ansi -DBIT64 -DUSEGETTIME -I../include"
make -C "$src/csdp-source/lib" -j4 libsdp.a
make -C "$src/csdp-source/solver" csdp LIBS="-L../lib -lsdp -l:liblapack.so.3 -l:libblas.so.3 -lm"
g++ -std=c++17 -O2 -fno-fast-math -ffp-contract=off -shared -fPIC \
    "$study_dir/repo/runbooks/selector-transfer/sdp/certificate.cpp" \
    -o "$study_dir/build/libsdp-cert.so"
