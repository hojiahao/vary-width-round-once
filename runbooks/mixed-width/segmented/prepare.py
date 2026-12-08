"""Generate the experiment from hash-pinned CUDA sources in a fresh directory."""
import argparse
import hashlib
from pathlib import Path
import shutil


HERE = Path(__file__).resolve().parent
FROZEN_SOURCE = HERE.parent / "results" / "freeze" / "source"
HASHES = {
    "src/cuda/gpu_methods.cuh": "bac68b22794c9bad5b50753e15e3861cd32be9f473181a0dbe3cd037bd380973",
    "src/cuda/gpu_wide.cuh": "2f4f17a04ca068c407aa460cd0d2b5115c2050a8c3633c0d5396ee95cde01fdf",
    "src/cuda/gpu_residue.cuh": "63a8a0a24ff26920d865d1b8f40e27a5fb6c1df401adf98ca19f33a52ec4579c",
    "runbooks/eigenspectrum/certified_gpu.cu": "87128d724efef40550330a1b7866c1379af51a874d8962b2e4e0a3b74dde3a8c",
}


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"expected exactly one baseline match for {old!r}")
    return source.replace(old,new)


def generate(root, out):
    out.mkdir(parents=True,exist_ok=False)
    for name, digest in HASHES.items():
        path = root/name
        if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise ValueError(f"baseline checksum mismatch for {path}")
        shutil.copyfile(path,out/path.name)
    for name in ("segment_host.hpp","segment_cap.cuh"):
        shutil.copyfile(HERE/name,out/name)
    path = out/"gpu_methods.cuh"
    source = path.read_text()
    source = replace_once(source,'#include "gpu_wide.cuh"','#include "gpu_wide.cuh"\n#include "segment_host.hpp"')
    source = replace_once(source,'}  // namespace detail','#include "segment_cap.cuh"\n}  // namespace detail')
    source = replace_once(source,'void run(Method method, const double* a, const double* bt, double* out)', 'void run(Method method, const double* a, const double* bt, double* out, int segments=0)')
    source = replace_once(source,'        std::vector<int> qplan;', '''        std::vector<ozsegment::Magnitude> segment_rows,segment_cols;
        if (segments) {
            segments = std::min(segments,k_);
            segment_rows = segment_scratch_.scan(a,left_,rows,k_,segments);
            segment_cols = segment_scratch_.scan(bt,right_,cols,k_,segments);
        }
        std::vector<int> qplan;''')
    source = replace_once(source,'                const int q = detail::get_channels(r.width, c.width, k_, cache, basis_);', '''                int q = detail::get_channels(r.width, c.width, k_, cache, basis_);
                if (segments) {
                    const std::size_t idx = qplan.size();
                    const auto refined = ozsegment::channels(
                        &segment_rows[(idx/cols.groups.size())*segments],
                        &segment_cols[(idx%cols.groups.size())*segments],segments,k_,basis_.product);
                    if (q >= 0 && (refined < 0 || refined > q))
                        throw std::logic_error("segment bound exceeded the width bound");
                    q = refined;
                }''')
    source = replace_once(source,'    detail::Buffer<int> sums_;','    detail::SegmentScratch segment_scratch_;\n    detail::Buffer<int> sums_;')
    path.write_text(source)
    path = out/"certified_gpu.cu"
    source = path.read_text()
    source = replace_once(source,'        case -2: return Method::automatic_mixed;', '        case -4: case -3: case -2: return Method::automatic_mixed;')
    source = replace_once(source,'w.result.value);\n        cuda_check(cudaMemcpy(output','w.result.value, method==-3 ? 16 : (method==-4 ? 1 : 0));\n        cuda_check(cudaMemcpy(output')
    path.write_text(source)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--baseline",type=Path,default=FROZEN_SOURCE)
    args=parser.parse_args()
    generate(args.baseline,args.out)
