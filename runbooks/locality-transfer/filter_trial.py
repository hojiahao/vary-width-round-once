"""Follow-up. Compare a two-sided rounding test with the original wide path."""
import argparse
import csv
import ctypes as ct
from hashlib import sha256
import json
from pathlib import Path
import random
import time

import numpy as np
from threadpoolctl import threadpool_limits

from benchmark import Backends, POLICIES
from application import evaluate
from workloads import digest, read_catalog, squared_distances, transition, verify


class FilterTrial(Backends):
    def __init__(self):
        super().__init__()
        self.name = "libfiltered.so"
        func = ct.CDLL(str(Path(self.name).resolve())).run_certified
        orig = self.implementations["libcalibrated.so"]
        func.argtypes, func.restype = orig.argtypes, orig.restype
        self.filtered = func

    def run(self, name, a, bt, out):
        if name.startswith("filtered_"):
            name = name[len("filtered_"):]
            error = self.filtered(a.ctypes.data, bt.ctypes.data, len(a), len(bt), a.shape[1],
                                  POLICIES[name], out.ctypes.data, self.stats)
            if error:
                raise RuntimeError(error.decode())
            return self.stats[0]
        return super().run(name, a, bt, out)


def cpu_reference(a, bt):
    fn = ct.CDLL(str(Path("libaudit.so").resolve())).reference
    fn.argtypes = [ct.c_int]*3 + [ct.c_void_p]*3
    fn.restype = ct.c_int
    out = np.empty((len(a), len(bt)))
    if fn(len(a), len(bt), a.shape[1], a.ctypes.data, bt.ctypes.data, out.ctypes.data):
        raise ArithmeticError("CPU reference failed")
    return out


def test_extremes(backend):
    # Include exact cancellation, ties, signed underflow, intermediate
    # overflow, odd dimensions and positive and negative full-range terms.
    rng = np.random.default_rng(30599)
    tiny = np.nextafter(0., 1.)
    big = np.finfo(float).max
    count = 0
    for k in (7, 33, 63, 129, 1001):
        a, bt = (np.ldexp(rng.uniform(-1., 1., (n, k)), rng.integers(-1074, 1024, (n, k)))
                 for n in (77, 83))
        a[:5] = 0.
        bt[:5] = 0.
        a[0, :3] = [big, big, tiny]
        bt[0, :3] = [2., -2., 1.]
        a[1, :3] = [1., 2.**-53, tiny]
        bt[1, :3] = [1., 1., 0.]
        bt[2, :3] = [1., 1., 1.]
        a[2, 0] = -tiny
        bt[3, 0] = 0.5
        a[5:37] = rng.normal(size=(32, k))
        bt[5:37] = rng.normal(size=(32, k))
        ref = cpu_reference(a, bt)
        out = np.empty_like(ref)
        for key in ("filtered_uniform", "filtered_bins32", "filtered_calibrated"):
            backend.run(key, a, bt, out)
            if digest(out) != digest(ref):
                raise ArithmeticError(f"Mismatch at k={k}, {key}")
        count += out.size
    return count


def run_case(scale, a, bt, ref, raw, backend, rng, writer, methods=None):
    case = f"fiji_{scale}"
    order = ["uniform", "bins32", "calibrated", "filtered_uniform", "filtered_bins32",
             "filtered_calibrated", "nearsum", "g20fast", "g20accurate"]
    if methods is not None:
        order = list(methods)
    out = np.empty_like(ref)
    expected = digest(ref)
    eligible = set(order)
    results = {}
    for rnd in range(-1, 22):
        rng.shuffle(order)
        for i, key in enumerate(order):
            start = time.perf_counter_ns()
            plan = backend.run(key, a, bt, out)
            ns = time.perf_counter_ns() - start
            mismatch = np.count_nonzero(out.view(np.uint64) != ref.view(np.uint64))
            signature = digest(out)
            if results.setdefault(key, (signature, plan)) != (signature, plan):
                raise ArithmeticError("Nonrepeatable output or plan")
            if mismatch:
                eligible.discard(key)
                if methods is not None or key.startswith("filtered") or key in ("uniform", "bins32", "calibrated"):
                    raise ArithmeticError(f"{case}/{key} disagrees on {mismatch} outputs in round {rnd}")
            writer.writerow(["product", case, rnd, key, i, ns, plan, signature, mismatch, ""])
    order = sorted(eligible)
    reference_readout = None
    left, right = digest(a), digest(bt)
    for rnd in range(8):
        rng.shuffle(order)
        for i, key in enumerate(order):
            ns, x, y, result, readout, stat = evaluate(case, raw, backend, key, out)
            if (x, y, result) != (left, right, expected):
                raise ArithmeticError(f"Kernel or output changed {case}/{key}")
            if reference_readout is None:
                reference_readout = readout, stat
            if reference_readout != (readout, stat):
                raise ArithmeticError("Changed scientific readout")
            writer.writerow(["application", case, rnd, key, i, ns, results[key][1], result, 0, readout])
    return dict(left=left, transposed_right=right, reference=expected, readout=readout, mean_square=stat)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", type=Path)
    parser.add_argument("exact", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    args.dest.mkdir(exist_ok=False)
    backend = FilterTrial()
    raw = read_catalog(args.inputs)
    distances = squared_distances(raw)
    rng = random.Random(204271)
    metadata = {"seed": 204271, "stress_coordinates": test_extremes(backend),
                "filter_library": sha256(Path(backend.name).read_bytes()).hexdigest()}
    print("stress coordinates", metadata["stress_coordinates"], flush=True)
    with (args.dest / "paired.csv").open("x", newline="") as f, threadpool_limits(limits=1, user_api="blas"):
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["scope", "case", "round", "method", "position", "ns", "bin", "sha256",
                         "mismatches", "readout"])
        for scale in (100, 200, 150, 250):
            a = transition(distances, scale)
            bt = np.ascontiguousarray(a.T)
            if scale in (100, 200):
                with np.load(args.exact / f"fiji_{scale}.npz") as data:
                    if digest(a) != digest(data["a"]) or digest(bt) != digest(data["bt"]):
                        raise ValueError(scale)
                    ref = data["ref"]
            else:
                ref = cpu_reference(a, bt)
                verify(f"fiji_{scale}", a, bt, ref)
            metadata[f"fiji_{scale}"] = run_case(scale, a, bt, ref, raw, backend, rng, writer)
            f.flush()
            (args.dest / "meta.json").write_text(json.dumps(metadata, indent=2) + "\n")
            print("finished", scale, flush=True)


if __name__ == "__main__":
    main()
