"""Paired Fiji runs for wide scheduling, interval filtering and residue packing."""
import argparse
import csv
import ctypes as ct
from hashlib import sha256
import json
from pathlib import Path
import random

import numpy as np
from threadpoolctl import threadpool_limits

from filter_trial import cpu_reference, run_case, test_extremes
from workloads import digest, read_catalog, squared_distances, transition, verify


METHODS = {
    "uniform": ("original", 0),
    "bins32": ("original", 32),
    "filtered_uniform": ("filter", 0),
    "filtered_bins32": ("filter", 32),
    "merged_bins32": ("merge", 32),
    "both_bins32": ("both", 32),
    "fast_bins32": ("fast", 32),
    "fast_uniform": ("fast", 0),
    "nearsum": ("nearsum", -10),
}


class WideTrial:
    def __init__(self, libraries):
        self.functions = {}
        self.stats = (ct.c_uint64 * 4)()
        for key, path in libraries.items():
            func = ct.CDLL(str(path.resolve())).run_certified
            func.argtypes = [ct.c_void_p] * 2 + [ct.c_int] * 4 + [ct.c_void_p] * 2
            func.restype = ct.c_char_p
            self.functions[key] = func

    def run(self, name, a, bt, out):
        library, policy = METHODS[name]
        error = self.functions[library](a.ctypes.data, bt.ctypes.data, len(a), len(bt),
                                        a.shape[1], policy, out.ctypes.data, self.stats)
        if error:
            raise RuntimeError(f"{name}: {error.decode()}")
        if name == "nearsum":
            return ""
        if self.stats[0] != policy:
            raise RuntimeError(f"{name}: requested {policy}, executed {self.stats[0]}")
        return self.stats[0]


class StressChecks:
    """Use the third slot of the legacy stress test to check all extra builds."""
    def __init__(self, backend):
        self.backend = backend

    def run(self, name, a, bt, out):
        if name in METHODS:
            self.backend.run(name, a, bt, out)
            return
        if name != "filtered_calibrated":
            raise KeyError(name)
        # The previous fixed-32 output already passed the independent CPU check.
        expected = digest(out)
        for key in METHODS:
            if key in ("filtered_uniform", "filtered_bins32", "nearsum"):
                continue
            self.backend.run(key, a, bt, out)
            if digest(out) != expected:
                raise ArithmeticError(f"Extreme input mismatch at K={a.shape[1]}, {key}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--libdir", type=Path, default=Path("../lib"))
    parser.add_argument("--candidate", action="append", default=[], metavar="NAME",
                        help="compare NAME.so in --libdir using fixed 32-bit bins")
    args = parser.parse_args()
    libraries = {name: args.libdir / f"{name}.so" for name in ("original", "merge", "filter", "both", "fast")}
    libraries["nearsum"] = Path("libnearsum.so")
    for name in args.candidate:
        if not name.isidentifier() or name in libraries or name + "_bins32" in METHODS:
            parser.error(f"invalid or duplicate candidate: {name}")
        libraries[name] = args.libdir / f"{name}.so"
        METHODS[name + "_bins32"] = (name, 32)
    backend = WideTrial(libraries)
    raw = read_catalog(Path("."))
    distances = squared_distances(raw)
    args.dest.mkdir(parents=True, exist_ok=False)
    seed = 204271
    rng = random.Random(seed)
    metadata = {
        "seed": seed,
        "methods": METHODS,
        "numpy": np.__version__,
        "binary_sha256": {p.name: sha256(p.read_bytes()).hexdigest()
                          for p in [*libraries.values(), Path("libaudit.so")]},
        "stress_methods": [name for name in METHODS if name != "nearsum"],
        "stress_coordinates": test_extremes(StressChecks(backend)),
    }
    if metadata["stress_coordinates"] != 31955:
        raise ArithmeticError("Incomplete stress trial")
    print("stress coordinates per local method", metadata["stress_coordinates"], flush=True)
    with (args.dest / "paired.csv").open("x", newline="") as f, threadpool_limits(limits=1, user_api="blas"):
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["scope", "case", "round", "method", "position", "ns", "bin", "sha256",
                         "mismatches", "readout"])
        for scale in (100, 200, 150, 250):
            case = f"fiji_{scale}"
            a = transition(distances, scale)
            bt = np.ascontiguousarray(a.T)
            ref = cpu_reference(a, bt)
            verify(case, a, bt, ref)
            displacement = np.einsum("ij,ij->i", distances, ref)
            expected = dict(left=digest(a), transposed_right=digest(bt), reference=digest(ref),
                            readout=digest(displacement), mean_square=float(displacement.mean()).hex())
            print("CPU reference verified", case, expected["reference"], flush=True)
            actual = run_case(scale, a, bt, ref, raw, backend, rng, writer, methods=METHODS)
            if expected != actual or digest(a) != expected["left"] or digest(bt) != expected["transposed_right"]:
                raise ArithmeticError(f"Changed inputs, product or readout for {case}")
            metadata[case] = actual
            f.flush()
            (args.dest / "meta.json").write_text(json.dumps(metadata, indent=2) + "\n")
            print("finished", case, flush=True)


if __name__ == "__main__":
    main()
