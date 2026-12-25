"""Paired A100 end-to-end runs on the complete BCSST24 structural pencil."""
import os
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "4"

import csv
import gzip
from pathlib import Path
import shutil
from statistics import median
import subprocess

import numpy as np
from scipy.linalg import eigh

from case import BOOK, CASE, N, digest, setup, write_json, write_rows

METHODS = {"uniform": 0, "fixed32": 32, "mixed": -2, "nearsum": -10}
SEED = 78014701
ROUNDS = 7


def gpu_binaries(args):
    source = args.archive / "source"
    if not args.rebuild_gpu:
        return args.archive / "lib/fast.so", source / "libnearsum.so"
    folder = args.output.resolve() / "build"
    folder.mkdir()
    cuda = Path("/usr/local/cuda")
    command = [str(cuda / "bin/nvcc"), "-std=c++17", "-O3", "-arch=sm_80", "--cudart",
               "shared", "-shared", "-Xcompiler=-fPIC,-fno-gnu-unique", "-Xlinker=-Bsymbolic",
               "-Isrc/cuda", "-Xptxas=-v", "-DOZAKI_ENABLE_INTERVAL_FILTER",
               "-DOZAKI_ENABLE_MERGED_WIDE", "-DOZAKI_PACK_CHANNELS=4", "-DOZAKI_PACK_BARRETT=1",
               "runbooks/eigenspectrum/certified_gpu.cu", "-lcublas", "-o", str(folder / "fast.so")]
    subprocess.run(command, cwd=source, check=True)
    subprocess.run(["bash", BOOK.parent / "eigenspectrum/nearsum/build.sh", folder],
                   env=dict(os.environ, CUDA_PATH=str(cuda), CUDA_ARCH="sm_80"), check=True)
    return folder / "fast.so", folder / "libnearsum.so"


def compare(rows):
    """Pair each named control with mixed before taking medians."""
    paired = []
    for rep in range(1, ROUNDS + 1):
        group = {row["method"]: row for row in rows if row["round"] == rep}
        if set(group) != set(METHODS):
            raise ValueError(f"Missing policy in round {rep}")
        for baseline in ("uniform", "fixed32", "nearsum"):
            base, new = group[baseline], group["mixed"]
            p = base["product1_ms"] + base["product2_ms"]
            q = new["product1_ms"] + new["product2_ms"]
            paired.append(dict(round=rep, baseline=baseline, candidate="mixed",
                               products_ratio=p / q, products_saved_ms=p - q,
                               total_ratio=base["total_ms"] / new["total_ms"],
                               total_saved_ms=base["total_ms"] - new["total_ms"]))
    summary = []
    for name in ("uniform", "fixed32", "nearsum"):
        group = [r for r in paired if r["baseline"] == name]
        fields = ("products_ratio", "products_saved_ms", "total_ratio", "total_saved_ms")
        summary.append(dict(baseline=name, candidate="mixed", pairs=len(group),
                            **{field: median(r[field] for r in group) for field in fields},
                            products_wins=sum(r["products_saved_ms"] > 0 for r in group),
                            total_wins=sum(r["total_saved_ms"] > 0 for r in group)))
    return paired, summary


def independent_checks(args, audit, k, m):
    # The archived checker opens two fixed Matrix Market names. Only the aliases
    # below use its original prefix. Both files contain the pinned arena data.
    aliases = []
    try:
        for role, letter in zip("km", "AB"):
            path = args.output / f"ELSES_MATRIX_{CASE}_{letter}.mtx"
            with gzip.open(args.inputs / f"bcsst{role}24.mtx.gz") as src, path.open("xb") as dst:
                aliases.append(path)
                shutil.copyfileobj(src, dst)
        audit.main(CASE)
    finally:
        for path in aliases:
            path.unlink()
    alt = eigh(k.toarray(order="F"), m.toarray(order="F"), eigvals_only=True, driver="gvx",
               check_finite=False, overwrite_a=True, overwrite_b=True)
    with np.load(args.output / f"{CASE}-endpoints.npz") as ref:
        inside = (alt >= ref["lower"]) & (alt <= ref["upper"])
        check = dict(driver="gvx", inside=int(inside.sum()), count=len(alt),
                     max_difference=float(np.max(np.abs(alt - ref["values"]))))
    write_json(args.output / f"{CASE}-second-eigensolver.json", check)


def main():
    args, solver, audit, k, m, environment = setup(__doc__, "gvd")
    fast, nearsum = gpu_binaries(args)
    solver.libs.update(local=solver.load_gemm(fast), nearsum=solver.load_gemm(nearsum))
    environment.update(seed=SEED, rounds=ROUNDS, methods=METHODS, gpu_rebuilt=args.rebuild_gpu,
                       libraries={"fast": digest(fast), "nearsum": digest(nearsum)},
                       nearsum_workspace_mib=8192)
    write_json(args.output / "environment.json", environment)
    with (args.output / "gpu.txt").open("x") as sink:
        subprocess.run(["nvidia-smi", "-q"], stdout=sink, check=True)
    rng = np.random.default_rng(SEED)
    reference, rows = {}, []
    with (args.output / f"{CASE}-timings.csv").open("x", newline="") as stream:
        for rep in range(ROUNDS + 1):
            order = list(METHODS)
            if rep:
                rng.shuffle(order)
            for pos, label in enumerate(order):
                try:
                    result = solver.solve_verify(k, m, METHODS[label], CASE,
                                                 save=not reference, reference=reference)
                except Exception as exc:
                    write_json(args.output / "failure.json",
                               dict(round=rep, position=pos, method=label, error=repr(exc)))
                    raise
                row = dict(case=CASE, round=rep, position=pos, method=label, **result)
                if not rows:
                    writer = csv.DictWriter(stream, fieldnames=row.keys())
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
                rows.append(row)
                print(rep, label, round(row["total_ms"], 2), "ms, gaps",
                      row["disjoint_gaps"], "/", N - 1, flush=True)
    independent_checks(args, audit, k, m)
    paired, summary = compare(rows)
    write_rows(args.output / "paired.csv", paired)
    write_rows(args.output / "paired-medians.csv", summary)


if __name__ == "__main__":
    main()
