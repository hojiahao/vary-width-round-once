"""Specialise the verified GEMM recovery/fallback for I-RA with outward rounding."""
from pathlib import Path
from shutil import copyfile

root=Path(__file__).resolve().parent.parent
out=root/'build'/'directed'
out.mkdir(parents=True,exist_ok=True)
def replace_once(s,old,new):
    if s.count(old)!=1:raise RuntimeError('unexpected source near '+old[:80])
    return s.replace(old,new)
# Split shared wide integer primitives from its GEMM kernel to avoid a circular inclusion.
s=(root/'gpu_wide.cuh').read_text()
primitives,kernel=s.split('__global__ void fallback_kernel',1)
(out/'wide_base.cuh').write_text(primitives+'}\n')
d=(root/'directed'/'outward.cuh').read_text().replace('"gpu_wide.cuh"','"wide_base.cuh"')
(out/'outward.cuh').write_text(d)
kernel='__global__ void fallback_kernel'+kernel
kernel=replace_once(kernel,'unsigned pos[limbs]={}, neg[limbs]={};','unsigned pos[limbs]={}, neg[limbs]={};\n    if (i==j) outward::add_one(pos);')
kernel=replace_once(kernel,'((x^y)>>63)?neg:pos','((x^y)>>63)?pos:neg')
kernel=replace_once(kernel,'c[(size_t)i*n+j]=round_sum(pos,neg);','outward::enclose(pos,neg,c+2*(static_cast<std::size_t>(i)*n+j));')
(out/'gpu_wide.cuh').write_text('#pragma once\n#include "outward.cuh"\nnamespace ozwide {\n'+kernel)
s=(root/'gpu_residue.cuh').read_text()
s=replace_once(s,'#include <cuda_runtime.h>','#include <cuda_runtime.h>\n#include "outward.cuh"')
s=replace_once(s,'''    const auto bits = round_bits(x,ascale[ri]+bscale[ci],negative);
    out[static_cast<std::size_t>(ri)*out_cols + ci] = __longlong_as_double(static_cast<long long>(bits));''',
'''    outward::residue(x,tables.used[q],ascale[ri]+bscale[ci],negative,ri==ci,
                     out+2*(static_cast<std::size_t>(ri)*out_cols + ci));''')
(out/'gpu_residue.cuh').write_text(s)
copyfile(root/'gpu_methods.cuh',out/'gpu_methods.cuh')
copyfile(root/'directed'/'benchmark.cu',out/'benchmark.cu')
copyfile(root/'directed'/'api.cu',out/'api.cu')
