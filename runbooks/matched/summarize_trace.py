"""Summarize paired GPU kernel durations only. Exclude warmup round zero."""
from collections import Counter, defaultdict
import csv
import sqlite3
from statistics import median

from trace_variants import CASES, METHODS, TRACE


QUERY = """
SELECT r.text, s.value, count(*), sum(k.end-k.start),
       min(k.registersPerThread), max(k.registersPerThread), max(k.localMemoryPerThread)
FROM NVTX_EVENTS r JOIN CUPTI_ACTIVITY_KIND_KERNEL k
  ON k.start >= r.start AND k.end <= r.end
JOIN StringIds s ON s.id=k.shortName
WHERE r.text LIKE 'run/%'
GROUP BY r.text, s.value ORDER BY r.text, s.value
"""


def main():
    expected = {(c, m, i) for c in CASES for m in METHODS for i in range(4)}
    with (TRACE / "checks.csv").open() as stream:
        checks = list(csv.DictReader(stream))
    observed = {(r["case"], r["method"], int(r["round"])) for r in checks}
    if observed != expected or len(checks) != len(expected) or any(int(r["differences"]) for r in checks):
        raise ValueError("incomplete or inconsistent bitwise checks")
    with sqlite3.connect(f"file:{TRACE}/variants.sqlite?mode=ro", uri=True) as db:
        entries = db.execute(QUERY).fetchall()
    timing = defaultdict(Counter)
    with (TRACE / "kernels.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["case", "method", "round", "kernel", "launches", "kernel_sum_ns",
                         "min_registers", "max_registers", "local_memory_bytes_per_thread"])
        for tag, name, count, ns, low, high, local in entries:
            _, case, method, rep = tag.split("/")
            key = case, method, int(rep)
            writer.writerow([*key, name, count, ns, low, high, local])
            timing[key]["total"] += ns
            if name in ("pack_kernel", "pack_vector_kernel"):
                timing[key]["pack"] += ns
            elif name in ("interval_filter", "fallback_kernel"):
                timing[key]["wide"] += ns
            elif name not in ("scan_kernel", "recover_kernel"):
                timing[key]["blas_other"] += ns
            timing[key][name] += ns
    if set(timing) != expected:
        raise ValueError(f"unexpected NVTX ranges: {set(timing) ^ expected}")
    stages = ("total", "scan_kernel", "pack", "pack_kernel", "pack_vector_kernel",
              "recover_kernel", "wide", "interval_filter", "fallback_kernel", "blas_other")
    with (TRACE / "stages.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["case", "method", "stage", "rounds", "fast_ms", "variant_ms",
                         "median_paired_saved_ms", "median_paired_speedup"])
        for case in CASES:
            for method in METHODS:
                for stage in stages:
                    ref = [timing[case, "fast", i][stage] for i in (1, 2, 3)]
                    alt = [timing[case, method, i][stage] for i in (1, 2, 3)]
                    gain = median(a-b for a, b in zip(ref, alt)) / 1e6
                    ratio = median(a/b for a, b in zip(ref, alt)) if all(ref) and all(alt) else ""
                    writer.writerow([case, method, stage, 3, median(ref)/1e6, median(alt)/1e6, gain, ratio])
                    if stage == "total":
                        print(case, method, "kernel sum ms", median(alt)/1e6, "paired speedup", ratio)


if __name__ == "__main__":
    main()
