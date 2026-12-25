"""Recompute matched device timings, isolated kernel traces and polymer product checks."""
import argparse
from collections import Counter, defaultdict
import csv
import math
from pathlib import Path
import sqlite3
from statistics import median

from run_matched import METHODS, SPLITS, read_manifest, validate_case_rows, write_csv

POLICIES = (*METHODS, "auto-timed", "auto-dp")
HOT = ("4096", "1024", "4096")


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def matched(root, cases):
    rows = []
    for split in SPLITS:
        rows.extend(validate_case_rows(root / (split + ".csv"),
                                       [c for c in cases if c["split"] == split]))
    return rows


def checked(path, cases, policies, repeats):
    rows = read(path)
    expected = {(case, policy, rep) for case in cases for policy in policies
                for rep in range(repeats)}
    for row in rows:
        key = row["case"], row["method"], int(row["rep"])
        if key not in expected:
            raise ValueError(f"{path}: unexpected or duplicate timing {key}")
        expected.remove(key)
        if any(row[k] != cases[key[0]][k] for k in ("m", "n", "k")):
            raise ValueError(f"{path}: incorrect dimensions")
        if int(row["checked"]) != 512 or any(int(row[k]) for k in
                ("mismatches", "nonfinite_mismatches", "max_finite_ulp")):
            raise ValueError(f"{path}: witness check failed")
        if not math.isfinite(float(row["ms"])) or float(row["ms"]) <= 0:
            raise ValueError(f"{path}: invalid duration")
    if expected:
        raise ValueError(f"{path}: missing {len(expected)} observations")
    return rows


def summarize(rows, policies, cases):
    times = defaultdict(list)
    plans = defaultdict(set)
    for row in rows:
        key = row["case"], row["method"]
        times[key].append(float(row["ms"]))
        plans[key].add(row["selected"])
    if any(len(selected) != 1 for selected in plans.values()):
        raise ValueError("Plan changed between replicates")
    summary = []
    for case in cases:
        record = dict(case=case["case"], k=case["k"])
        for policy in policies:
            key = case["case"], policy
            record[policy] = median(times[key])
            record[policy + "_plan"] = next(iter(plans[key]))
        summary.append(record)
    return summary


def kernel_stage(name):
    if "pack_kernel" in name or "pack_vector_kernel" in name:
        return "pack"
    if "recover_kernel" in name:
        return "recover"
    if "scan_kernel" in name:
        return "scan"
    if "gemm" in name.lower():
        return "gemm"
    return "other"


def stages(root, label, subset):
    data = checked(root / (label + ".csv"), subset, METHODS, 5)
    ranges = {"|".join((r["case"], r["method"], r["rep"])): r for r in data}
    query = """
    SELECT r.text, s.value, SUM(k.end-k.start)
    FROM NVTX_EVENTS r JOIN CUPTI_ACTIVITY_KIND_KERNEL k
      ON k.start >= r.start AND k.end <= r.end
    JOIN StringIds s ON s.id=k.demangledName
    WHERE r.text LIKE '%|%|%' GROUP BY r.text, s.value
    """
    totals = defaultdict(Counter)
    db = sqlite3.connect((root / (label + ".sqlite")).resolve().as_uri() +
                         "?mode=ro&immutable=1", uri=True)
    try:
        for tag, name, ns in db.execute(query):
            totals[tag][kernel_stage(name)] += ns
    finally:
        db.close()
    if set(totals) != set(ranges):
        raise ValueError(f"{label}: unmatched NVTX ranges")
    result = []
    for tag, durations in sorted(totals.items()):
        row = ranges[tag]
        record = dict(build=label, case=row["case"], method=row["method"],
                      rep=row["rep"], profiled_ms=row["ms"])
        for stage in ("scan", "pack", "gemm", "recover", "other"):
            record[stage + "_ms"] = durations[stage] / 1e6
        result.append(record)
    return result


def polymer(root, size):
    rows = read(root / "polymer" / f"PPE{size}.csv")
    keys = {(product, method, rep) for product in ("G", "R")
            for method in POLICIES for rep in range(8)}
    hashes = defaultdict(set)
    elapsed = Counter()
    for row in rows:
        product, method, rep = row["product"], row["method"], int(row["rep"])
        keys.remove((product, method, rep))
        hashes[product].add((row["left_sha"], row["right_sha"], row["result_sha"]))
        ms = float(row["ms"])
        if int(row["compared"]) != size * size or int(row["differences"]) or not 0 < ms < math.inf:
            raise ValueError(f"PPE{size}: failed product or timing check")
        if rep:
            elapsed[method, rep] += ms
    if keys or any(len(variants) != 1 for variants in hashes.values()):
        raise ValueError(f"PPE{size}: missing timings or changing operand/result hashes")
    return [dict(case=f"PPE{size}", rep=rep, **{m: elapsed[m, rep] for m in POLICIES})
            for rep in range(1, 8)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.results
    output = args.output
    manifest = read_manifest()
    cases = {c["case"]: c for c in manifest}
    if read(root / "inputs.csv") != manifest:
        raise ValueError("Source input manifest changed")
    output.mkdir(exist_ok=True, parents=True)
    for version in ("base", "joint", "compat", "compat2", "joint2", "base2"):
        if version.startswith("compat") and not (root / version).exists():
            continue
        summary = summarize(matched(root / version, manifest), METHODS, manifest)
        print(version, round(sum(r["auto"] for r in summary), 6))
    paired = []
    for order in ("all", "reverse"):
        raw = checked(root / "dp" / (order + ".csv"), cases, POLICIES, 11)
        if list(dict.fromkeys(r["case"] for r in raw)) != sorted(cases, reverse=order == "reverse"):
            raise ValueError(f"{order}: unexpected input order")
        by_order = summarize(raw, POLICIES, manifest)
        for row in by_order:
            row["best_fixed"] = min(row[m] for m in ("global", "group8", "group32"))
        write_csv(output / ("forward.csv" if order == "all" else "reverse.csv"), by_order)
        print(order, {m: round(sum(r[m] for r in by_order), 6)
                      for m in (*POLICIES, "best_fixed")})
        paired.extend(raw)
    records = summarize(paired, POLICIES, manifest)
    write_csv(output / "paired.csv", records)
    for group in (records, [r for r in records if int(r["k"]) <= 1024]):
        print(len(group), {m: round(sum(r[m] for r in group), 6) for m in POLICIES})
        print("DP wins", {m: sum(r["auto-dp"] < r[m] for r in group) for m in POLICIES[:-1]})
    hot = {c for c, r in cases.items() if (r["m"], r["n"], r["k"]) == HOT}
    subset = {c: r for c, r in cases.items() if c in hot or r["seed"] in ("4970671", "4986509")}
    traces = []
    for label in ("trace", "tracejoint"):
        rows = stages(root, label, subset)
        traces.extend(rows)
        for stage in ("scan_ms", "pack_ms", "gemm_ms", "recover_ms", "other_ms"):
            total = sum(median(r[stage] for r in rows if r["case"] == c and r["method"] == "auto")
                        for c in sorted(hot))
            print(label, "hot six", stage, round(total, 6))
    write_csv(output / "stages.csv", traces)
    products = []
    for size in (354, 3594):
        rows = polymer(root, size)
        products.extend(rows)
        print(size, {m: round(median(r[m] for r in rows), 6) for m in POLICIES})
    write_csv(output / "products.csv", products)


if __name__ == "__main__":
    main()
