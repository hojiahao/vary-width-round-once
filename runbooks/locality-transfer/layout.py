"""Count rectangles and outputs routed to the wide accumulator."""
import argparse
import csv
from itertools import product
import json
from math import prod
from pathlib import Path

import numpy as np
from workloads import digest


def widths(rows):
    # frexp normalizes even subnormals. Restoring the integer mantissa lets
    # us find the last occupied bit without an approximate logarithm.
    frac, upper = np.frexp(np.abs(rows))
    sig = np.ldexp(frac, 53).astype(np.int64)
    trailing = np.frexp(sig & -sig)[1] - 1
    lo = np.where(sig, upper - 53 + trailing, 10000).min(axis=1)
    hi = np.where(sig, upper, -10000).max(axis=1)
    return np.maximum(hi - lo, 0)


def groups(w, step):
    if not step:
        return [(int(w.max()), len(w))]
    bins = (w + step - 1) // step
    return [(int(w[bins == b].max()), int(np.count_nonzero(bins == b))) for b in np.unique(bins)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("exact", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    inputs = json.loads((args.exact / "inputs.json").read_text())
    modulus = prod(p for p in range(2, 252) if all(p % d for d in range(2, p)))
    with args.output.open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["case", "bin", "row_groups", "col_groups", "rectangles",
                         "wide_rectangles", "wide_outputs", "outputs"])
        for name, spec in inputs.items():
            with np.load(args.exact / f"{name}.npz") as data:
                a, bt = data["a"], data["bt"]
            if digest(a) != spec["left"] or digest(bt) != spec["transposed_right"]:
                raise ValueError(name)
            left, right = widths(a), widths(bt)
            k = spec["k"]
            if k * 125**2 > 2**31 - 1:
                raise ValueError("This diagnostic assumes one inner panel")
            for step in (0, 8, 32):
                rows, cols = groups(left, step), groups(right, step)
                wide = [m * n for (u, m), (v, n) in product(rows, cols)
                        if 2 * k * (2**u - 1) * (2**v - 1) >= modulus]
                writer.writerow([name, step, len(rows), len(cols), len(rows) * len(cols),
                                 len(wide), sum(wide), spec["outputs"]])


if __name__ == "__main__":
    main()
