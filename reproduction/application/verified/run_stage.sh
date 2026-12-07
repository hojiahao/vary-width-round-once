#!/usr/bin/env bash
set -eu
# Run from the project root; the source archive digest is in results/verified/source.sha256.
src=build/cxsc-src
lib=build/cxsc-out
artifact=build/vendor-download/cxsc-2-5-4.tar.gz
mkdir -p "$src" "$lib" application/captured-verified results/verified
tar -xzf "$artifact" --strip-components=1 -C "$src"
cmake -S "$src" -B "$lib" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD=11 -DCMAKE_CXX_STANDARD_REQUIRED=ON '-DCMAKE_CXX_FLAGS_RELEASE=-O1 -DNDEBUG -w'
cmake --build "$lib" --target cxsc -j 8
python3 application/verified/instrument.py "$src/CToolbox/Modules/linsys.cpp" build/linsys-observed.cpp
g++ -O2 -std=gnu++11 -w -I"$lib" -I"$src/CToolbox/Modules" -I"$src/src" -I"$src/src/fi_lib" -I"$src/src/rts" -I"$src/src/asm" application/verified/run.cpp build/linsys-observed.cpp -L"$lib" -Wl,-rpath,"$PWD/$lib" -lcxsc -o build/verified_stage
for input in bcsstk02 pantheon40; do
    build/verified_stage "data/$input.txt" "application/captured-verified/$input"
done
build/reference_operands application-verified application/captured-verified/*.operands
