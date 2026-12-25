"""Trace each host call and its device kernels. Launch API work overlaps kernels."""
import argparse
import csv
from pathlib import Path
import sqlite3
from statistics import median


def profile(path):
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    ranges = db.execute("SELECT text,start,end FROM NVTX_EVENTS WHERE text GLOB '[12]00/*/*'").fetchall()
    if len(ranges) != 30:
        raise ValueError("Expected 30 marked ranges")
    for label, start, end in ranges:
        kernels = db.execute("""SELECT s.value,k.end-k.start,k.correlationId
             FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName=s.id
             WHERE k.start>=? AND k.end<=?""", (start, end)).fetchall()
        launches = dict(db.execute("""SELECT correlationId,end-start
             FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE start>=? AND end<=?""", (start, end)))
        if not kernels:
            raise ValueError(label)
        wide = [(ns, cid) for name, ns, cid in kernels if 'fallback_kernel' in name]
        check = sum(ns for name, ns, _ in kernels if 'interval_filter' in name)
        duration = sum(ns for ns, _ in wide)
        yield [*label.split("/"), end-start, len(wide), duration, check,
               sum(ns for _, ns, _ in kernels)-duration-check,
               sum(launches[cid] for _, cid in wide)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    rows = list(profile(args.trace))
    with args.trace.with_suffix(".csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["scale", "plan", "round", "host_ns", "wide_launches", "wide_ns",
                         "filter_ns", "other_kernels_ns", "wide_host_api_ns"])
        writer.writerows(rows)
    for key in sorted({(r[0], r[1]) for r in rows}):
        subset = [r for r in rows if tuple(r[:2]) == key]
        print(*key, "median host, wide, filter, other kernels, wide launch API (ms)",
              *(round(median(r[i] for r in subset) / 1e6, 4) for i in [3, 5, 6, 7, 8]))


if __name__ == "__main__":
    main()
