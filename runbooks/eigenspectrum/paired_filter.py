"""Paired complete ELSES solves with interchangeable CUDA backends, including NearSum."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import scipy
from scipy.io import mmread
from scipy.linalg import eigh
from threadpoolctl import threadpool_info

import experiment as solver


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args):
    folder = args.output.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((Path(__file__).parent / "scientific-inputs.json").read_text())
    libraries = {name: args.lib / (name + ".so")
                 for name in ("original", "filter", "merge", "both", "fast")}
    libraries["nearsum"] = args.nearsum
    for name in args.candidate:
        if not name.isidentifier() or name in libraries:
            raise ValueError(f"Invalid or duplicate candidate library: {name}")
        libraries[name] = args.lib / (name + ".so")
    backends = {name: solver.load_gemm(path) for name, path in libraries.items()}
    solver.libs["nearsum"] = backends["nearsum"]
    solver.D = folder
    methods = {
        "uniform": ("original", 0),
        "fixed32": ("original", 32),
        "filtered-uniform": ("filter", 0),
        "filtered32": ("filter", 32),
        "merged32": ("merge", 32),
        "both32": ("both", 32),
        "fast32": ("fast", 32),
        "nearsum": ("nearsum", -10),
    }
    if args.cross_plan:
        methods = {
            "fast-uniform": ("fast", 0),
            "fast8": ("fast", 8),
            "fast32": ("fast", 32),
            "fast-mixed": ("fast", -2),
            "nearsum": ("nearsum", -10),
        }
    for name in args.candidate:
        if name + "32" in methods:
            raise ValueError(f"Conflicting candidate method: {name}")
        methods[name + "32"] = (name, 32)
    matrices = []
    hashes = {}
    for letter in "AB":
        path = args.inputs / f"ELSES_MATRIX_{args.case}_{letter}.mtx"
        hashes[path.name] = digest(path)
        if hashes[path.name] != manifest[path.name]["sha256"]:
            raise ValueError(f"Unexpected ELSES matrix: {path}")
        a = mmread(path).tocsr()
        a.sort_indices()
        a.indices = a.indices.astype(np.int32)
        a.indptr = a.indptr.astype(np.int32)
        if not np.isfinite(a.data).all() or (a != a.T).nnz:
            raise ValueError(f"Invalid matrix: {path}")
        matrices.append(a)
    metadata = dict(methods=methods, seed=args.seed, rounds=args.rounds, inputs=hashes,
                    libraries={k: digest(path) for k, path in libraries.items()},
                    numpy=np.__version__, scipy=scipy.__version__, blas=threadpool_info())
    (folder / "environment.json").write_text(json.dumps(metadata, indent=2))
    rng = np.random.default_rng(args.seed)
    reference = {}
    writer = None
    with (folder / f"{args.case}-timings.csv").open("x", newline="") as sink:
        for rep in range(args.rounds + 1):
            order = list(methods)
            if rep:
                rng.shuffle(order)
            for pos, label in enumerate(order):
                lib, policy = methods[label]
                solver.libs["local"] = backends[lib]
                row = solver.solve_verify(*matrices, policy, args.case, save=not reference,
                                          reference=reference)
                if row["disjoint_gaps"] != matrices[0].shape[0] - 1:
                    raise ArithmeticError("Intervals overlap")
                obs = dict(case=args.case, round=rep, position=pos, method=label, **row)
                if writer is None:
                    writer = csv.DictWriter(sink, fieldnames=obs.keys())
                    writer.writeheader()
                writer.writerow(obs)
                sink.flush()
                print(args.case, rep, label, round(row["total_ms"], 2),
                      round(row["product1_ms"] + row["product2_ms"], 2), flush=True)
    alt = eigh(*(a.toarray() for a in matrices), eigvals_only=True, driver="gvx",
               check_finite=False)
    with np.load(folder / f"{args.case}-endpoints.npz") as ref:
        inside = (alt >= ref["lower"]) & (alt <= ref["upper"])
        check = dict(driver="gvx", inside=int(inside.sum()), count=len(alt),
                     max_difference=float(np.max(abs(alt - ref["values"]))))
    (folder / f"{args.case}-second-eigensolver.json").write_text(json.dumps(check, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("PPE354", "PPE3594"))
    parser.add_argument("--lib", type=Path, required=True)
    parser.add_argument("--nearsum", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=22081751)
    parser.add_argument("--cross-plan", action="store_true",
                        help="hold optimized arithmetic fixed while varying the partition")
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--candidate", action="append", default=[], metavar="NAME",
                        help="also evaluate NAME.so from --lib with the same 32-bit bins")
    run(parser.parse_args())
