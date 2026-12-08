"""Independent verified linear solve on a released BCS stiffness matrix."""
import argparse
import csv
import ctypes as C
import gzip
import hashlib
import json
from pathlib import Path
import platform
import random
import struct
import time

import numpy as np
import scipy
from scipy.io import mmread
from scipy.linalg import cho_factor, cho_solve
from threadpoolctl import threadpool_info

DP = C.POINTER(C.c_double)
U64P = C.POINTER(C.c_uint64)
POLICIES = {"uniform": 0, "group8": 8, "group32": 32, "auto-mixed": -2}
MATRICES = {
    "BCSSTK14": (1806, "bcsstruc2", "9ec9a34b7df5c84a819ded555a2ef2cb398127b593d24bcd88f5e407b1eaa1aa"),
    "BCSSTK13": (2003, "bcsstruc1", "4cc1206dce6081cd72065368f28c7beb093786c215f88c9d56b0dd6451779646"),
}

def pointer(a):
    if a.dtype != np.float64 or not a.flags.c_contiguous:
        raise TypeError("expected a contiguous native binary64 array")
    return a.ctypes.data_as(DP)

def now():
    return time.perf_counter_ns() / 1e6

def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()

def measured(a, code, gpu, cert):
    n = len(a)
    start = now()
    b = np.zeros(n)
    b[0] = 1.0
    factor = cho_factor(a, lower=True, overwrite_a=False, check_finite=False)
    x = np.ascontiguousarray(cho_solve(factor, b, check_finite=False))
    r = np.ascontiguousarray(cho_solve(factor, np.eye(n), check_finite=False))
    after_solve = now()
    at = np.ascontiguousarray(a.T)
    product = np.empty((n, n))
    stats = (C.c_uint64 * 4)()
    error = gpu(pointer(r), pointer(at), n, n, n, code, pointer(product), stats)
    if error:
        raise RuntimeError(error.decode())
    after_product = now()
    lo, hi, bounds = np.empty(n), np.empty(n), np.empty(4)
    arrays = (a, r, product, x, b, lo, hi, bounds)
    rc = cert(n, *(pointer(t) for t in arrays))
    if rc or not np.isfinite(lo).all() or not np.isfinite(hi).all() or np.any(lo > hi):
        raise RuntimeError(f"interval verification failed, status {rc}")
    stop = now()
    row = dict(total_ms=stop-start, solve_and_inverse_ms=after_solve-start,
               product_ms=after_product-after_solve, enclosure_ms=stop-after_product,
               chosen=int(stats[0]), q=bounds[0], inverse_norm_bound=bounds[1],
               residual_norm_bound=bounds[2], solution_err_bound=bounds[3])
    return row, (product, lo, hi), r, at

def main():
    ap = argparse.ArgumentParser()
    for name in ("lib", "cert", "matrix", "output"):
        ap.add_argument("--"+name, type=Path, required=True)
    ap.add_argument("--case", choices=MATRICES, default="BCSSTK14")
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--seed", type=int, default=81752)
    ap.add_argument("--nearsum-lib", type=Path, help="add cuOzBLAS NearSum to the paired comparison")
    ap.add_argument("--time-selector", action="store_true", help="add the time-calibrated mixed selector")
    args = ap.parse_args()
    if args.rounds < 0:
        ap.error("--rounds must be nonnegative")
    dest = args.output
    dest.mkdir(parents=True, exist_ok=True)
    source_sha = hashlib.sha256(args.matrix.read_bytes()).hexdigest()
    dim, collection, expected_sha = MATRICES[args.case]
    if source_sha != expected_sha:
        raise ValueError(f"observed matrix hash differs from preregistered {args.case} archive")
    with gzip.open(args.matrix, "rb") as source:
        sparse = mmread(source).tocsr()
    a = sparse.toarray(order="C")
    n = len(a)
    if a.shape != (dim,dim) or not np.array_equal(a, a.T):
        raise ValueError("unexpected matrix shape/symmetry")
    gpu = C.CDLL(str(args.lib.resolve())).run_certified
    gpu.argtypes = [DP, DP, C.c_int, C.c_int, C.c_int, C.c_int, DP, U64P]
    gpu.restype = C.c_char_p
    cert = C.CDLL(str(args.cert.resolve())).certify_linear
    cert.argtypes = [C.c_int] + [DP]*8
    cert.restype = C.c_int
    seed = args.seed
    metadata = dict(case=args.case, rhs="first unit load", dim=n, nnz=int(sparse.nnz),
                    source=f"https://math.nist.gov/pub/MatrixMarket2/Harwell-Boeing/{collection}/{args.case.lower()}.mtx.gz",
                    source_sha256=source_sha, matrix_sha256=digest(a), shuffle_seed=seed,
                    python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                    blas=threadpool_info(), gpu_lib_sha256=hashlib.sha256(args.lib.read_bytes()).hexdigest(),
                    certificate_lib_sha256=hashlib.sha256(args.cert.read_bytes()).hexdigest())
    methods = dict(POLICIES)
    if args.time_selector:
        methods["auto-time"] = -3
    backends = {name: gpu for name in methods}
    if args.nearsum_lib is not None:
        near = C.CDLL(str(args.nearsum_lib.resolve())).run_certified
        near.restype, near.argtypes = gpu.restype, gpu.argtypes
        methods["nearsum"], backends["nearsum"] = -10, near
        metadata.update(nearsum_workspace_mib=8192, nearsum_lib_sha256=hashlib.sha256(args.nearsum_lib.read_bytes()).hexdigest())
    (dest/"metadata.json").write_text(json.dumps(metadata, indent=2, default=lambda x: getattr(x, "__qualname__", str(x)))+"\n")
    rng = random.Random(seed)
    refs = {}
    with (dest/"timings.csv").open("w", newline="") as outfile:
        writer = None
        for rep in range(args.rounds+1):
            order = list(methods)
            if rep:
                rng.shuffle(order)
            for pos, method in enumerate(order):
                stats, arrays, r, at = measured(a, methods[method], backends[method], cert)
                record = dict(case=args.case, round=rep, position=pos, method=method, **stats)
                for label, array in zip(("product","lower","upper"), arrays):
                    words = array.view(np.uint64)
                    if label not in refs:
                        refs[label] = words.copy()
                        np.save(dest/(label+".npy"), array, allow_pickle=False)
                    differences = int(np.count_nonzero(words != refs[label]))
                    record[label+"_compared"] = words.size
                    record[label+"_differences"] = differences
                    record[label+"_sha256"] = digest(array)
                    if differences:
                        raise RuntimeError(f"{method}, {label}: {differences} differing words")
                if rep == 0 and pos == 0:
                    # Legacy dense input format, transposed right operand and zero appended witnesses.
                    with (dest/"inverse-stiffness.bin").open("wb") as f:
                        f.write(struct.pack("<IIII",n,n,n,0))
                        r.astype("<f8",copy=False).tofile(f)
                        at.astype("<f8",copy=False).tofile(f)
                    print("uniform reference products saved",flush=True)
                if writer is None:
                    writer = csv.DictWriter(outfile, fieldnames=list(record))
                    writer.writeheader()
                writer.writerow(record)
                outfile.flush()
                print(rep,pos,method,record['total_ms'],record['chosen'],flush=True)

if __name__ == "__main__":
    main()
