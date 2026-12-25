"""From the staged source directory: python3 -B runbooks/matched/trace_variants.py"""
import csv
import ctypes as ct
import hashlib
import json
from pathlib import Path
import random
import struct
import subprocess
import sys

METHODS = ("fast", "vector", "buckets", "direct", "joint")
RECTANGLES = ("plain_1024x1024x8192_s4970671", "sparsehard_4096x4096x256_s4986509")
CASES = (*RECTANGLES, "PPE3594-G", "PPE3594-R")
TRACE = Path("../traces")


def capture():
    sys.path.insert(0, "runbooks/eigenspectrum")
    import experiment as ex
    import numpy as np
    from scipy.io import mmread

    nvtx = ct.CDLL("libnvToolsExt.so.1")
    libs = {v: ex.load_gemm(f"../lib/{v}.so") for v in METHODS}
    rng = random.Random(78014701)
    with (TRACE / "checks.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["case", "method", "round", "order", "selected", "outputs",
                         "differences", "sha256"])

        def profile(label, a, bt, policy, golden=None):
            m, k = a.shape
            n = len(bt)
            out = np.empty((m, n), dtype=np.float64)
            expected = None
            for rep in range(4):
                order = list(METHODS)
                if rep:
                    rng.shuffle(order)
                for position, method in enumerate(order):
                    stats = (ct.c_uint64 * 4)()
                    nvtx.nvtxRangePushA(f"run/{label}/{method}/{rep}".encode())
                    try:
                        error = libs[method](ex.dp(a), ex.dp(bt), m, n, k, policy, ex.dp(out), stats)
                    finally:
                        nvtx.nvtxRangePop()
                    if error:
                        raise RuntimeError(error)
                    digest = ex.sha(out)
                    if expected is None:
                        if method != "fast" or (golden and digest != golden):
                            raise ValueError(f"bad reference for {label}")
                        expected = out.view(np.uint64).copy()
                        plan = stats[0]
                    diff = int(np.count_nonzero(out.view(np.uint64) != expected))
                    writer.writerow([label, method, rep, position, stats[0], m*n, diff, digest])
                    stream.flush()
                    if diff or stats[0] != plan:
                        raise ArithmeticError((label, method, rep, diff, stats[0], plan))
            print(label, plan, digest, flush=True)

        with Path("runbooks/matched/matched-inputs.csv").open() as f:
            manifest = {r["case"]: r for r in csv.DictReader(f)}
        for label in RECTANGLES:
            path = Path("inputs") / (label + ".bin")
            with path.open("rb") as f:
                if hashlib.sha256(f.read()).hexdigest() != manifest[label]["sha256"]:
                    raise ValueError(f"input mismatch {label}")
                f.seek(0)
                m, n, k, _ = struct.unpack("<IIII", f.read(16))
            raw = np.memmap(path, dtype=np.float64, mode="c", offset=16, shape=((m+n), k))
            profile(label, raw[:m], raw[m:], -1)

        for label, left, right, golden in polymer_inputs(ex, np, mmread):
            profile(label, left, right, 32, golden)


def polymer_inputs(ex, np, mmread):
    folder = Path("../results/PPE3594")
    hashes = json.loads((folder/"PPE3594-operands.json").read_text())
    x = np.load(folder/"PPE3594-eigenvectors.npy")
    with np.load(folder/"PPE3594-endpoints.npz") as endpoints:
        values = endpoints["values"]
    n = len(x)
    def enclose(letter):
        matrix = mmread(f"ELSES_MATRIX_PPE3594_{letter}.mtx").tocsr()
        matrix.sort_indices()
        matrix.indices = matrix.indices.astype(np.int32)
        matrix.indptr = matrix.indptr.astype(np.int32)
        return ex.enclose(matrix, x)
    blo, bhi = enclose("B")
    alo, ahi = enclose("A")
    rlo, rhi = np.empty_like(x), np.empty_like(x)
    args = (values, alo, ahi, blo, bhi, rlo, rhi, np.empty(n), np.empty(n))
    if ex.out.residual_enclosure(n, *(ex.dp(z) for z in args)):
        raise ArithmeticError("residual computation failed")
    for key, operand in (("x", x), ("blo", blo), ("rlo", rlo)):
        if hashes[key] != ex.sha(operand):
            raise ValueError(f"PPE operand mismatch: {key}")
    xt = np.ascontiguousarray(x.T)
    yield "PPE3594-G", xt, np.ascontiguousarray(blo.T), hashes["gproduct"]
    yield "PPE3594-R", xt, np.ascontiguousarray(rlo.T), hashes["rproduct"]


if __name__ == "__main__":
    if sys.argv[1:] == ["--capture"]:
        capture()
    else:
        TRACE.mkdir(exist_ok=True)
        nsys = "/usr/local/cuda/bin/nsys"
        target = str(TRACE / "variants")
        subprocess.run([nsys, "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
                        "--force-overwrite=true", "--output=" + target, sys.executable, "-Bu",
                        __file__, "--capture"], check=True)
        subprocess.run([nsys, "export", "--type=sqlite", "--force-overwrite=true",
                        "--output=" + target + ".sqlite", target + ".nsys-rep"], check=True)
        subprocess.run([sys.executable, "-B", Path(__file__).with_name("summarize_trace.py")], check=True)
