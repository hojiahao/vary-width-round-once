"""Isolate suffix bucketing at both bin widths on the recorded PPE3594 operands."""
import csv
import ctypes as ct
from pathlib import Path
import random
import sys
from time import perf_counter_ns

import numpy as np
from scipy.io import mmread
from trace_variants import polymer_inputs

sys.path.insert(0, "runbooks/eigenspectrum")
import experiment as ex


def main():
    rng = random.Random(226153)
    names = ("fast", "buckets", "vector_direct", "joint")
    libs = {name: ex.load_gemm(f"../lib/{name}.so") for name in names}
    with Path("../results/buckets.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["case", "bin", "round", "position", "method", "ns", "sha256"])
        for label, left, right, expected in polymer_inputs(ex, np, mmread):
            n = len(left)
            out = np.empty_like(left)
            arguments = ex.dp(left), ex.dp(right), n, n, n
            dest, stats = ex.dp(out), (ct.c_uint64 * 4)()
            order = [(width, name) for width in (8, 32) for name in names]
            for rep in range(8):
                if rep:
                    rng.shuffle(order)
                for position, (width, name) in enumerate(order):
                    out.fill(np.nan)
                    run = libs[name]
                    t0 = perf_counter_ns()
                    error = run(*arguments, width, dest, stats)
                    ns = perf_counter_ns() - t0
                    if error or stats[0] != width or ex.sha(out) != expected:
                        raise ArithmeticError((label, rep, name, width, error, stats[0]))
                    writer.writerow([label, width, rep, position, name, ns, expected])
                stream.flush()
            print(label, "64 products matched the reference")


if __name__ == "__main__":
    main()
