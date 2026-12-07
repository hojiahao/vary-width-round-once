#!/usr/bin/env bash
set -eu
src=build/cxsc-src
lib=build/cxsc-o3
cmake -S "$src" -B "$lib" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD=11 -DCMAKE_CXX_STANDARD_REQUIRED=ON '-DCMAKE_CXX_FLAGS_RELEASE=-O3 -DNDEBUG -w'
cmake --build "$lib" --target cxsc -j 8
python3 application/verified/integrate.py "$src/CToolbox/Modules/linsys.cpp" build/linsys-integrated.cpp
g++ -O3 -std=gnu++11 -w -I"$lib" -I"$src/CToolbox/Modules" -I"$src/src" -I"$src/src/fi_lib" -I"$src/src/rts" -I"$src/src/asm" application/verified/integrated.cpp build/linsys-integrated.cpp -L"$lib" -Wl,-rpath,"$PWD/$lib" -lcxsc -ldl -o build/verified_integrated_o3
