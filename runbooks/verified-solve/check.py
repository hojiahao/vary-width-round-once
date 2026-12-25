"""Recompute the C-XSC table from raw runs and inspect every saved solution interval."""
import argparse
import csv
import math
import statistics
import struct
from pathlib import Path

TIMES = ["total_ms", "inverse_ms", "certificate_ms"]
HEADER = ["matrix", "n", "threads", "rounds", *TIMES, "max_width", "intervals_disjoint_from_first"]


def read_csv(path):
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def require(condition, case):
    if not condition:
        raise ValueError(f"invalid or missing record in {case}")


def inspect_solve(root, case, n, workers, rounds, reference):
    prefix = f"{case}-{workers}"
    rows = read_csv(root / f"{prefix}.csv")
    require(len(rows) == rounds + 1, prefix)
    for rep, row in enumerate(rows, -1):
        require(int(row["rep"]) == rep and int(row["n"]) == n, prefix)
        require(int(row["omp_threads"]) == int(row["blas_threads"]) == workers, prefix)
        require(int(row["valid_intervals"]) == n and int(row["return_code"]) == 0, prefix)
        total, inverse, certificate = [float(row[key]) for key in TIMES]
        require(math.isfinite(total) and inverse > 0 and certificate > 0 and
                inverse + certificate <= total, prefix)
        data = (root / f"{prefix}-{rep}.bin").read_bytes()
        bounds = list(struct.iter_unpack("<dd", data))
        require(len(bounds) == n, prefix)
        require(all(math.isfinite(lo) and math.isfinite(hi) and lo <= hi for lo, hi in bounds), prefix)
        width = max(hi - lo for lo, hi in bounds)
        require(math.isclose(width, float(row["max_width"]), rel_tol=1e-14), prefix)
        if not reference:
            reference.extend(bounds)
        require(all(hi >= lo0 and hi0 >= lo for (lo, hi), (lo0, hi0)
                    in zip(bounds, reference)), prefix)
    medians = [statistics.median(float(r[key]) for r in rows[1:]) for key in TIMES]
    max_width = max(float(r["max_width"]) for r in rows[1:])
    return [case, n, workers, rounds, *medians, max_width, 0]


def summarize(root, threads, rounds):
    for workers in threads:
        replay, = read_csv(root / f"replay-{workers}.csv")
        require(int(replay["n"]) == 1086 and int(replay["workers"]) == workers and
                int(replay["endpoints"]) == 2 * 1086**2 and int(replay["differences"]) == 0,
                f"replay-{workers}")
    for case, n in [("bcsstk10", 1086), ("bcsstk24", 3562)]:
        reference = []
        for workers in threads:
            yield inspect_solve(root, case, n, workers, rounds, reference)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path(__file__).resolve().parent / "paired")
    args = parser.parse_args()
    actual = [dict(zip(HEADER, map(str, row))) for row in summarize(args.root, [2, 1], 3)]
    expected = read_csv(args.root / "summary.csv")
    require(len(expected) == len(actual), "summary")
    for x, y in zip(actual, expected):
        require(x == y, x["matrix"])
        print(x["matrix"], x["threads"], "thread(s), median ms", *(x[k] for k in TIMES))
    print("OK: 16 complete solves including warm-ups, 37,184 solution intervals, "
          "2,358,792 archived certificate endpoints per thread setting.")
