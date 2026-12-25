"""Build directed I - R*A using this checkout's joint planner and exact kernels."""
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CUDA = ROOT / "src/cuda"


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"check directed rounding adapter near {old}")
    return text.replace(old, new)


def generate(directory):
    # Include shared primitives before outward.cuh. The two changed epilogues
    # consume the exact magnitude, never the rounded binary64 product.
    directory.mkdir(parents=True, exist_ok=True)
    wide = (CUDA / "gpu_wide.cuh").read_text()
    marker = "template<class Schedule>\n__global__ void fallback_kernel"
    base, kernel = wide.split(marker)
    (directory / "wide_base.cuh").write_text(base + "}\n")
    kernel = replace_once(kernel, "unsigned pos[limbs]={}, neg[limbs]={};",
                          "unsigned pos[limbs]={}, neg[limbs]={};\n    if (i == j) outward::add_one(pos);")
    kernel = replace_once(kernel, "add_product(pos, neg, a[", "add_product(neg, pos, a[")
    kernel = replace_once(kernel, "c[(size_t)i*n+j]=round_sum(pos,neg);",
                          "outward::enclose(pos, neg, c + 2 * (std::size_t(i)*n+j));")
    (directory / "gpu_wide.cuh").write_text(
        '#pragma once\n#include "outward.cuh"\nnamespace ozwide {\n' + marker + kernel)

    residue = (CUDA / "gpu_residue.cuh").read_text()
    residue = replace_once(residue, "double& result = out[static_cast<std::size_t>(ri)*out_cols + ci];", "")
    residue = replace_once(residue, """    const auto bits = round_bits(x,exponent,negative);
    result = __longlong_as_double(static_cast<long long>(bits));""",
                           """    outward::residue(x, tables.used[q], exponent, negative, ri == ci,
                     out + 2 * (std::size_t(ri)*out_cols + ci));""")
    (directory / "gpu_residue.cuh").write_text('#include "outward.cuh"\n' + residue)
    shutil.copyfile(CUDA / "gpu_methods.cuh", directory / "gpu_methods.cuh")


def command(work, sm):
    directory = work / "directed"
    generate(directory)
    return ["nvcc", "-std=c++17", "-O3", f"-arch=sm_{sm}", "-Xcompiler=-fPIC",
            f"-I{directory}", f"-I{HERE}", f"-I{CUDA}", f"-I{ROOT / 'runbooks/selector-transfer'}",
            "-DOZAKI_ENABLE_ADAPTIVE_SELECTOR", "-DOZAKI_ENABLE_MERGED_WIDE",
            "-DOZAKI_GARNER_RECIPROCAL=1", "-DOZAKI_ENABLE_VECTOR_PACK",
            "-DOZAKI_PACK_BARRETT=1", "-DOZAKI_PACK_CHANNELS=4", HERE / "directed.cu"]


def compile_library(work, sm):
    subprocess.run([*command(work, sm), "--shared", "-lcublas", "-o", work / "libdirected.so"],
                   check=True)
