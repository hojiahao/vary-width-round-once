"""Recompute the CPU tabulation and logical plans from archived rows with Python alone."""
import argparse
from bisect import bisect_right
from collections import defaultdict
import csv
import hashlib
from itertools import accumulate, product
import json
import math
import operator
from pathlib import Path
from statistics import median

N = 3562
PRIMES = [p for p in range(251, 1, -1) if all(p % d for d in range(2, math.isqrt(p) + 1))]
PRODUCTS = list(accumulate(PRIMES, operator.mul))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(file):
    with file.open(newline="") as stream:
        return list(csv.DictReader(stream))


def groups(widths, width):
    bins = defaultdict(list)
    for value in widths:
        bins[(value + width - 1) // width if width else 0].append(value)
    return [(len(entries), max(entries)) for entries in bins.values()]


def recompute(left, right, width):
    rows, columns = groups(left, width), groups(right, width)
    rectangles = len(rows) * len(columns)
    fallback = outputs = work = padded = maximum = 0
    for (m, a), (n, b) in product(rows, columns):
        bound = 2 * N * (2**a - 1) * (2**b - 1)
        channels = bisect_right(PRODUCTS, bound) + 1 if bound else 0
        maximum = max(maximum, channels)
        if channels > len(PRODUCTS):
            fallback += 1
            outputs += m * n
        else:
            work += m * n * N * channels
            padded += math.ceil(m / 16) * math.ceil(n / 16) * math.ceil(N / 32) * 8192 * channels
    cost = padded + 2 * len(PRIMES) * N * outputs + 350_000_000 * (rectangles - 1)
    return dict(min_x=min(left), max_x=max(left), min_right=min(right), max_right=max(right),
                rectangles=rectangles, fallback_rectangles=fallback, fallback_outputs=outputs,
                modular_work=work, padded_modular_work=padded, max_required_channels=maximum,
                proxy_cost=cost)


def check(folder, inputs):
    summary = json.loads((folder / "summary.json").read_text())
    environment = json.loads((folder / "environment.json").read_text())
    frozen = json.loads(Path(__file__).with_name("frozen.json").read_text())
    require(environment["frozen"] == frozen, "Changed source or data manifest")
    for name, item in frozen["inputs"].items():
        require(hashlib.sha256((inputs / name).read_bytes()).hexdigest() == item["sha256"], name)
    require(environment["driver"] == summary["driver"] == "gv", "Expected CPU gv")
    require(summary["modes"] == environment["n"] == N, "Unexpected order")
    widths, intervals, plans, samples = [
        read_csv(folder / f"{name}.csv") for name in ("widths", "intervals", "plans", "exact-references")
    ]
    for table in (widths, intervals):
        require([int(r["index"]) for r in table] == list(range(N)), "Incomplete mode list")
    eigenvalues, radii, bounds = [], [], []
    for row in intervals:
        value, radius, lo, hi = (float(row[key]) for key in ("eigenvalue", "radius", "lower", "upper"))
        require(all(map(math.isfinite, (value, radius, lo, hi))) and radius >= 0, "Invalid interval")
        require(lo <= value - radius and hi >= value + radius, "Invalid outward endpoint")
        eigenvalues.append(value)
        radii.append(radius)
        bounds.append((hi, lo))
    require(eigenvalues == sorted(eigenvalues), "Unordered spectrum")
    require((eigenvalues[0], eigenvalues[-1]) == (summary["min_eigenvalue"], summary["max_eigenvalue"]),
            "Incorrect spectrum extrema")
    require(median(radii) == summary["nearest_eigenvalue_radius_median"] and
            max(radii) == summary["nearest_eigenvalue_radius_max"], "Incorrect radii")
    last, disjoint = -math.inf, 0
    for hi, lo in sorted(bounds):
        if lo > last:
            last, disjoint = hi, disjoint + 1
    require(disjoint == summary["disjoint_intervals"], "Incorrect disjoint interval count")
    coordinates = {(int(r["i"]), int(r["j"])) for r in samples}
    grid = {(i * N // 10, j * N // 10) for i in range(10) for j in range(10)}
    require(len(coordinates) == len(samples) == 228 and grid <= coordinates, "Invalid witness grid")
    require(all(0 <= min(i, j) <= max(i, j) < N for i, j in coordinates), "Invalid witness index")
    require(all(math.isfinite(float.fromhex(r[field])) for r in samples
                for field in ("gram_ref", "residual_ref")), "Nonfinite reference")
    require(2 * len(samples) == summary["exact_dense_dot_references"] and
            3 * len(samples) == summary["checked_sparse_and_residual_entries"], "Witness count")
    require(len(plans) == 6, "Incomplete plans")
    print(f"{N} modes, {disjoint} disjoint intervals, {2 * len(samples)} dense references")
    for name, column in (("orthogonality", "mx_lower"), ("residual", "residual_lower")):
        left = [int(r["x"]) for r in widths]
        right = [int(r[column]) for r in widths]
        require(min(left + right) >= 0 and max(left + right) <= 2098, "Invalid binary64 width")
        observed = {int(r["bin"]): r for r in plans if r["call"] == name}
        require(set(observed) == {0, 8, 32}, "Missing bin")
        costs = {}
        for width, row in observed.items():
            expected = recompute(left, right, width)
            require(all(int(row[k]) == v for k, v in expected.items()), f"{name} {width} plan mismatch")
            costs[width] = expected["proxy_cost"]
        candidate = min((32, 8), key=costs.get)
        chosen = candidate if costs[candidate] < 0.94 * costs[0] else 0
        require(all(r["cpu_replay_selected"] == str(w == chosen) for w, r in observed.items()),
                "Incorrect mixed choice")
        print(f"{name} CPU plan {chosen}, {observed[chosen]['fallback_outputs']}/{N*N} wide outputs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--inputs", type=Path)
    args = parser.parse_args()
    check(args.folder, args.inputs or args.folder.parent / "inputs")
