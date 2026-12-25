"""In-memory calculations with the exact-output subset of the GPU backends."""
import argparse
import csv
import json
from pathlib import Path
import random
import time

import numpy as np
from threadpoolctl import threadpool_limits

from benchmark import Backends, METHODS
import ecg
from workloads import digest, read_catalog, squared_distances, transition


def eligible(path):
    results = {}
    with (path / "timings.csv").open() as f:
        for row in csv.DictReader(f):
            good = results.setdefault(row["case"], set(METHODS))
            if int(row["mismatches"]):
                good.discard(row["method"])
    return results


def evaluate(case, raw, backend, key, out):
    scale = int(case.split("_")[-1])
    is_trace = case.startswith("ecg")
    start = time.perf_counter_ns()
    if is_trace:
        a = ecg.trajectory(raw, scale)
        bt = a
    else:
        distances = squared_distances(raw)
        a = transition(distances, scale)
        bt = np.ascontiguousarray(a.T)
    backend.run(key, a, bt, out)
    if is_trace:
        # Fraction of lag energy carried by the leading mode.
        values = np.linalg.eigvalsh(out)
        statistic = values[-1] / np.trace(out)
    else:
        # Expected squared displacement from each starting hypocentre, in km^2.
        values = np.einsum("ij,ij->i", distances, out)
        statistic = values.mean()
    elapsed = time.perf_counter_ns() - start
    if not np.isfinite(statistic):
        raise ArithmeticError(f"Nonfinite statistic for {case}/{key}")
    return elapsed, digest(a), digest(bt), digest(out), digest(values), float(statistic).hex()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", type=Path)
    parser.add_argument("measurements", type=Path)
    args = parser.parse_args()
    meta = json.loads((args.measurements / "inputs.json").read_text())
    valid = eligible(args.measurements)
    rng = random.Random(810341)
    backend = Backends()
    ecg_values = ecg.read_trace(args.inputs)
    catalog = read_catalog(args.inputs)
    with (args.measurements / "applications.csv").open("x", newline="") as f, threadpool_limits(limits=1, user_api="blas"):
        writer = csv.writer(f)
        writer.writerow(["case", "round", "method", "position", "ns", "product", "readout", "statistic"])
        for case, spec in meta.items():
            if "counts" in case:
                continue
            raw = ecg_values if case.startswith("ecg") else catalog
            order = [key for key in METHODS if key in valid[case]]
            out = np.empty((spec["m"], spec["n"]))
            expected = None
            for rnd in range(8):
                rng.shuffle(order)
                for position, key in enumerate(order):
                    ns, a, bt, prod, readout, stat = evaluate(case, raw, backend, key, out)
                    if (a, bt, prod) != (spec["left"], spec["transposed_right"], spec["reference"]):
                        raise ArithmeticError(f"Changed inputs or product for {case}/{key}")
                    if expected is None:
                        expected = (readout, stat)
                    if (readout, stat) != expected:
                        raise ArithmeticError(f"Changed readout for {case}/{key}")
                    writer.writerow([case, rnd, key, position, ns, prod, readout, stat])
                f.flush()
            print(case, float.fromhex(stat), flush=True)


if __name__ == "__main__":
    main()
