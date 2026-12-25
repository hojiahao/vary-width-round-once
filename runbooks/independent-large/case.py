"""Load the pinned structural pencil and original solver from the A100 archive."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import scipy
from scipy.io import mmread
from threadpoolctl import threadpool_info, threadpool_limits

BOOK = Path(__file__).resolve().parent
RESULTS = BOOK.parents[2] / "data/experiments/results"
CASE = "BCSST24"
N = 3562
FROZEN = json.loads((BOOK / "frozen.json").read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def write_rows(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def load_solver(archive, output, rebuild):
    eigen = archive / "source/runbooks/eigenspectrum"
    sys.dont_write_bytecode = True
    with tempfile.TemporaryDirectory(prefix="saddledome-") as scratch:
        folder = eigen
        if rebuild:
            folder = Path(scratch)
            for script in ("experiment.py", "audit.py"):
                shutil.copyfile(eigen / script, folder / script)
            subprocess.run(["g++", "-std=c++17", "-O3", "-fPIC", "-shared", "-frounding-math",
                            "-fno-fast-math", "-ffp-contract=off", str(eigen / "outward.cpp"),
                            "-o", str(folder / "outward.so")], check=True)
        sys.path.insert(0, str(folder.resolve()))
        import experiment as solver
        import audit

        sys.path.pop(0)
        solver.D = audit.D = output.resolve()
        return solver, audit, digest(folder / "outward.so")


def setup(description, driver):
    if not __debug__:
        raise RuntimeError("Python assertions are required by the archived verifier")
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--archive", type=Path, default=RESULTS / "sc27-a100-20261222")
    parser.add_argument("--inputs", type=Path,
                        default=RESULTS / "sc27-independent-large-20261223/inputs")
    parser.add_argument("--output", type=Path, required=True)
    if driver == "gvd":
        parser.add_argument("--rebuild-gpu", action="store_true",
                            help="compile the archived fast configuration and cuOzBLAS for A100")
    args = parser.parse_args()
    rebuild = not (args.archive / "source/runbooks/eigenspectrum/outward.so").is_file()
    for name, expected in FROZEN["archive"].items():
        if driver == "gv" and Path(name).name not in ("experiment.py", "audit.py", "outward.cpp", "outward.so"):
            continue
        if rebuild and name.endswith("/outward.so"):
            continue
        if driver == "gvd" and args.rebuild_gpu and name in ("lib/fast.so", "source/libnearsum.so"):
            continue
        if digest(args.archive / name) != expected:
            raise ValueError(f"Changed A100 implementation: {name}")
    for name, spec in FROZEN["inputs"].items():
        if digest(args.inputs / name) != spec["sha256"]:
            raise ValueError(f"Unexpected matrix: {name}")
    solver, audit, outward_hash = load_solver(args.archive, args.output, rebuild)

    with threadpool_limits(limits=1):
        stiffness, mass = [
            mmread(args.inputs / f"bcsst{role}24.mtx.gz").tocsr() for role in "km"
        ]
    for matrix, count in ((stiffness, 159910), (mass, N)):
        matrix.sort_indices()
        matrix.indices = matrix.indices.astype(np.int32, copy=False)
        matrix.indptr = matrix.indptr.astype(np.int32, copy=False)
        if (matrix.shape != (N, N) or matrix.nnz != count or
                (matrix != matrix.T).nnz or not np.isfinite(matrix.data).all()):
            raise ValueError("Invalid BCSST24 matrix")
    if not np.all(mass.diagonal() > 0):
        raise ValueError("The mass must be diagonal and positive definite")
    args.output.mkdir(parents=True, exist_ok=False)
    pools = threadpool_info()
    for pool in pools:
        pool["filepath"] = Path(pool["filepath"]).name
        if callable(pool.get("version")):
            pool["version"] = pool["version"]()
    environment = dict(case=CASE, n=N, stiffness_nnz=stiffness.nnz, mass_nnz=mass.nnz,
                       driver=driver, numpy=np.__version__, scipy=scipy.__version__,
                       blas=pools, frozen=FROZEN, outward_sha256=outward_hash,
                       outward_rebuilt=rebuild,
                       files={name: digest(BOOK / name) for name in
                              ("PROTOCOL.md", "case.py", Path(sys.argv[0]).name)})
    return args, solver, audit, stiffness, mass, environment
