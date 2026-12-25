"""Recompute a same-host strong scaling or single-device panel study."""
import argparse
import csv
import math
from pathlib import Path
from statistics import median
import sys


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def devices(path, count):
    records = rows(path)
    if [int(r["rank"]) for r in records] != list(range(count)):
        raise ValueError(f"{path}: expected {count} GPUs")
    if len({r["bus"] for r in records}) != count or len({r["name"] for r in records}) != 1:
        raise ValueError(f"{path}: expected identical models and distinct PCI addresses")
    if any(int(r["free_bytes"]) < int(r["required_bytes"]) for r in records):
        raise ValueError(f"{path}: failed resource check")
    return [(r["bus"], r["name"], r["compute_capability"]) for r in records]


def checked_rows(folder, case, expected_devices):
    if (folder / "input.sha256").read_text().split()[0] != case["sha256"]:
        raise ValueError(f"{folder}: case digest mismatch")
    if devices(folder / "devices.csv", len(expected_devices)) != expected_devices:
        raise ValueError(f"{folder}: devices changed after preflight")
    times = rows(folder / "timing.csv")
    if len(times) != 2 * int(case["repetitions"]):
        raise ValueError(f"{folder}: incomplete or duplicate pairs")
    return times


def check_memory(folder, n):
    snapshots = rows(folder / "memory.csv")
    if len(snapshots) != 2:
        raise ValueError(f"{folder}: need both GPU memory records")
    for rank, row in enumerate(snapshots):
        single = 0 if rank else 24 * n * n
        stripe = (rank + 1) * n // 2 - rank * n // 2
        dual = 8 * n * (n + 2 * stripe)
        before, first, both = (int(row[f"free_{key}_bytes"])
                               for key in ("before_warmup", "after_single", "after_both"))
        expected = dict(n=n, rank=rank, single_dense_bytes=single, dual_dense_bytes=dual,
                        shared_trial_dense_bytes=max(single, dual), single_increment_bytes=before-first,
                        dual_increment_bytes=first-both, both_retained_bytes=before-both)
        if min(before, first, both) < 0 or any(int(row[k]) != v for k, v in expected.items()):
            raise ValueError(f"{folder}: invalid memory snapshot for GPU {rank}")


def summarize(n, times):
    fields = ["upload_ms", "product_ms", "gather_ms", "total_ms"]
    by_device = {1: [], 2: []}
    for index, row in enumerate(times):
        rep, position = divmod(index, 2)
        count = 1 + (rep + position) % 2
        expected = dict(n=n, rep=rep, position=position+1, gpus=count, panel=4096,
                        exact_dots=1024, compared_entries=n*n,
                        upload_bytes=(1+count)*8*n*n, return_bytes=8*n*n)
        if any(int(row[key]) != value for key, value in expected.items()):
            raise ValueError(f"order {n}: mismatched controls at data row {index+1}")
        data = {field: float(row[field]) for field in fields}
        if not all(math.isfinite(v) and v > 0 for v in data.values()):
            raise ValueError(f"order {n}: invalid timing")
        if abs(sum(data[f] for f in fields[:3]) - data["total_ms"]) > 3e-6:
            raise ValueError(f"order {n}: phase durations disagree with elapsed time")
        by_device[count].append(data)

    result = dict(n=n, pairs=len(times)//2)
    for count, values in by_device.items():
        for key in fields:
            result[f"gpu{count}_{key}"] = median(x[key] for x in values)
        result[f"gpu{count}_effective_tflops"] = 2 * n**3 / (1e9 * result[f"gpu{count}_product_ms"])
    for key in ["product", "total"]:
        column = key + "_ms"
        ratios = [a[column] / b[column] for a, b in zip(by_device[1], by_device[2])]
        result[f"{key}_paired_speedup"] = median(ratios)
        result[f"{key}_efficiency"] = median(ratios) / 2
        result[f"{key}_dual_wins"] = sum(x > 1 for x in ratios)
    return result


def panel_summary(n, times):
    by_panel = {2048: [], 4096: []}
    result = dict(n=n, pairs=len(times)//2, dense_bytes=24*n*n)
    for index, row in enumerate(times):
        rep, position = divmod(index, 2)
        panel = (2048, 4096)[(rep + position) % 2]
        p = min(panel, (n + 15) // 16 * 16)
        k = (n + 31) // 32 * 32
        scratch = 54 * (2*p*k + 4*p*p)
        expected = dict(n=n, rep=rep, position=position+1, panel=panel,
                        exact_dots=1024, compared_entries=n*n, dense_bytes=24*n*n,
                        scratch_bound_bytes=scratch)
        if any(int(row[key]) != value for key, value in expected.items()):
            raise ValueError(f"order {n}: inconsistent panel metadata at data row {index+1}")
        ms = float(row["product_ms"])
        if not math.isfinite(ms) or ms <= 0 or int(row["batches"]) < 1:
            raise ValueError(f"order {n}: invalid product timing or batch count")
        if int(row["free_before"]) <= 0 or int(row["free_warm"]) <= 0:
            raise ValueError(f"order {n}: invalid memory snapshot")
        by_panel[panel].append(ms)
        result[f"p{panel}_scratch_bound_bytes"] = scratch
    for panel, measurements in by_panel.items():
        ms = median(measurements)
        result[f"p{panel}_product_ms"] = ms
        result[f"p{panel}_effective_tflops"] = 2 * n**3 / (1e9 * ms)
    ratios = [small / large for small, large in zip(by_panel[2048], by_panel[4096])]
    result["paired_time_ratio_2048_over_4096"] = median(ratios)
    result["smaller_panel_wins"] = sum(x < 1 for x in ratios)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    base = parser.parse_args().directory
    mode = (base / "mode.txt").read_text().strip()
    if mode not in ("--smoke", "--full", "--panels"):
        raise ValueError("expected a GPU run")
    panels = mode == "--panels"
    hardware = devices(base / "preflight.csv", 1 if panels else 2)
    cases = rows(Path(__file__).with_name("cases.csv"))
    orders = {"--smoke": [65], "--full": [16384, 32768], "--panels": [8192, 16384, 32768]}
    result = []
    for case in cases:
        n = int(case["n"])
        if n in orders[mode]:
            times = checked_rows(base / case["n"], case, hardware)
            if not panels and (base / case["n"] / "memory.csv").exists():
                check_memory(base / case["n"], n)
            result.append(panel_summary(n, times) if panels else summarize(n, times))
    if [row["n"] for row in result] != orders[mode]:
        raise ValueError("missing or duplicate protocol cases")
    out = csv.DictWriter(sys.stdout, fieldnames=list(result[0]), lineterminator="\n")
    out.writeheader()
    out.writerows(result)


if __name__ == "__main__":
    main()
