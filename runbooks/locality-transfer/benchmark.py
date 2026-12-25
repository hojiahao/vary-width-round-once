"""Single-process, paired, host-to-host products. CPU reference work is untimed."""
import argparse
import csv
import ctypes as ct
import hashlib
import json
from pathlib import Path
import platform
import random
import subprocess
import time

import numpy as np

from ozfp import OzFP4, REVISION
from workloads import digest

HERE = Path(__file__).resolve().parent
POLICIES = {"uniform": 0, "bins8": 8, "bins32": 32, "mixed": -2, "calibrated": -3, "nearsum": -10}
INT8 = {"g20fast": 0, "g20accurate": 1, "g15fast": 2, "g15accurate": 3}
METHODS = [*POLICIES, *INT8, "ozfp", "ozfp_ldexp"]


class Backends:
    def __init__(self):
        # Resolve the same CUDA libraries for the native callers before importing torch.
        self.implementations = {}
        for lib in ("libcalibrated.so", "libnearsum.so"):
            fn = ct.CDLL(str(Path(lib).resolve())).run_certified
            fn.argtypes = [ct.c_void_p]*2 + [ct.c_int]*4 + [ct.c_void_p]*2
            fn.restype = ct.c_char_p
            self.implementations[lib] = fn
        self.gemmul = ct.CDLL(str(HERE / "gemmul/libgemmul.so")).compute
        self.gemmul.argtypes = [ct.c_int]*3 + [ct.c_void_p]*3 + [ct.c_int]
        self.gemmul.restype = ct.c_int
        self.oz = {"ozfp": OzFP4(), "ozfp_ldexp": OzFP4(exact_scaling=True)}
        self.stats = (ct.c_uint64 * 4)()

    def run(self, name, a, bt, out):
        m, k = a.shape
        n = len(bt)
        if name in POLICIES:
            key = "libnearsum.so" if name == "nearsum" else "libcalibrated.so"
            error = self.implementations[key](a.ctypes.data, bt.ctypes.data, m, n, k,
                                              POLICIES[name], out.ctypes.data, self.stats)
            if error:
                raise RuntimeError(error.decode())
            return self.stats[0] if name != "nearsum" else ""
        if name in INT8:
            status = self.gemmul(m, n, k, a.ctypes.data, bt.ctypes.data, out.ctypes.data, INT8[name])
            if status:
                raise RuntimeError(f"GEMMul8 status {status}")
        else:
            self.oz[name](a, bt, out)
        return ""


def run_case(name, operands, meta, backend, rng, repeats, writer):
    a, bt, ref = (operands[key] for key in ("a", "bt", "ref"))
    if any(digest(x) != meta[field] for x, field in
           ((a, "left"), (bt, "transposed_right"), (ref, "reference"))):
        raise ValueError("Unexpected operand or reference")
    changed = {key: [fn.changed_entries(a), fn.changed_entries(bt)] for key, fn in backend.oz.items()}
    outputs = {key: np.zeros_like(ref) for key in METHODS}
    fingerprints = {}
    for round_id in range(-1, repeats + 1):
        order = METHODS.copy()
        rng.shuffle(order)
        times = {}
        for position, key in enumerate(order):
            c = outputs[key]
            start = time.perf_counter_ns()
            plan = backend.run(key, a, bt, c)
            elapsed = time.perf_counter_ns() - start
            times[key] = (position, plan, elapsed)
        # Do no host verification between timed calls in a round.
        for key in order:
            c = outputs[key]
            fingerprint = digest(c)
            if fingerprints.setdefault(key, fingerprint) != fingerprint:
                raise ArithmeticError(f"{name}/{key} changed result bits in round {round_id}")
            mismatches = np.count_nonzero(c.view(np.uint64) != ref.view(np.uint64))
            if key in POLICIES and key != "nearsum" and mismatches:
                raise ArithmeticError(f"{name}/{key} disagrees with the CPU on {mismatches} outputs")
            writer.writerow([name, round_id, key, *times[key], mismatches, c.size, fingerprint])
            if round_id == 0:
                print(name, key, "mismatches", mismatches, flush=True)
    if digest(a) != meta["left"] or digest(bt) != meta["transposed_right"]:
        raise RuntimeError("Backend modified inputs")
    return changed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--rounds", type=int, default=21)
    parser.add_argument("--seed", type=int, default=885017)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("positive round count required")
    args.dest.mkdir(parents=True, exist_ok=False)
    source = args.source / "inputs.json"
    inputs = json.loads(source.read_text())
    (args.dest / "inputs.json").write_bytes(source.read_bytes())
    rng = random.Random(args.seed)
    backend = Backends()
    import torch
    import triton
    meta = dict(seed=args.seed, rounds=args.rounds, warmups=2, python=platform.python_version(),
                numpy=np.__version__, torch=torch.__version__, triton=triton.__version__,
                ozfp_source=REVISION, gemmul_version="3.5.7", changed_entries={})
    libraries = [Path(x) for x in ("libcalibrated.so", "libnearsum.so", "libaudit.so")]
    libraries.append(HERE / "gemmul/libgemmul.so")
    meta["binary_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in libraries}
    (args.dest / "before.txt").write_bytes(subprocess.check_output(["nvidia-smi"]))
    with (args.dest / "timings.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["case", "round", "method", "position", "bin", "ns", "mismatches", "outputs", "sha256"])
        for name, spec in inputs.items():
            with np.load(args.source / f"{name}.npz") as data:
                meta["changed_entries"][name] = run_case(name, data, spec, backend, rng, args.rounds, writer)
            f.flush()
    (args.dest / "after.txt").write_bytes(subprocess.check_output(["nvidia-smi"]))
    (args.dest / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
