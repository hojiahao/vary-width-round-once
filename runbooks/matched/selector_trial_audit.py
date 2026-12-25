"""Validate a selector_trial.py archive and separate plan choice from call overhead.

Run on the host with python3 -IB selector_trial_audit.py RUN_DIR [--calibration CSV].
The calibration CSV is the 2026-12-22 joint-kernel partition/rounds.csv. The
calibration is used only to verify the frozen shape policy, never to score it.
"""
import argparse
import csv
from collections import Counter, defaultdict
from decimal import Decimal
import json
from math import ceil, log2
from pathlib import Path
import random
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from selector_trial import (CALIBRATION, FIXED, METHODS, SEED, SHORT_DOT_Q, TIMINGS,
                            WITH_SHORT_DOT, digest, verify_round)


def shape(row):
    return tuple(int(row[k]) for k in ("m", "n", "k"))


def calibration_table(path):
    if digest(path) != CALIBRATION:
        raise ValueError("wrong shape-policy calibration data")
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            method = row["method"]
            if method.startswith("joint_") and method[6:] in FIXED:
                groups[shape(row)][method[6:]][row["case"]].append(Decimal(row["ms"]))
    return {dims: min(FIXED, key=lambda p: sum(median(t) for t in plans[p].values()))
            for dims, plans in sorted(groups.items())}


def verify(directory, table):
    info = json.loads((directory/"provenance.json").read_text())
    methods = tuple(info["methods"])
    if (methods not in (METHODS, WITH_SHORT_DOT) or info["seed"] != SEED
            or info["calibration_sha256"] != CALIBRATION or info["rounds"] < 1):
        raise ValueError("unexpected protocol")
    if methods == WITH_SHORT_DOT and info.get("short_dot_cutoff") != SHORT_DOT_Q:
        raise ValueError("unexpected short-dot cutoff")
    rng = random.Random(SEED)
    cases = info["cases"]
    permutation = list(range(len(cases)))
    rng.shuffle(permutation)  # Advance through the original input-order shuffle.
    with (directory/"case-medians.csv").open(newline="") as stream:
        medians = list(csv.DictReader(stream))
    if not cases or len(cases) != len(medians) or len({c["case"] for c in cases}) != len(cases):
        raise ValueError("incomplete or duplicated case list")
    audited = []
    with (directory/"rounds.csv").open(newline="") as stream:
        reader = csv.DictReader(stream)
        for case, saved in zip(cases, medians):
            dims = shape(case)
            name = case["case"]
            if any(saved[k] != v for k, v in case.items()):
                raise ValueError(f"manifest drift: {name}")
            closest = min(table, key=lambda s: sum(log2(x/y)**2 for x, y in zip(dims, s)))
            times = defaultdict(list)
            for rep in range(info["rounds"]):
                order = list(methods)
                rng.shuffle(order)
                reports = {}
                for pos, method in enumerate(order):
                    row = next(reader, None)
                    if not row or (row["case"], row["method"], int(row["rep"]), int(row["position"])) != (
                            name, method, rep, pos):
                        raise ValueError(f"missing or misordered timing: {name}/{rep}/{method}")
                    if (shape(row) != dims or int(row["checked"]) != int(case["references"])
                            or int(row["full_checked"]) != dims[0]*dims[1]
                            or int(row["mismatches"]) or int(row["full_mismatches"])
                            or row["uniform_q"] != saved["uniform_q"]
                            or row["selected"] != saved[method+"_selected"]):
                        raise ValueError(f"dimensions, selection or output failure: {row}")
                    for key in TIMINGS:
                        value = Decimal(row[key])
                        if not value.is_finite() or value < 0 or (value == 0 and key != "planning_us"):
                            raise ValueError(f"invalid interval: {row}")
                        times[method, key].append(value)
                    reports[method] = row
                verify_round(reports, dims[2])
                if reports["shape"]["selected"] != table[closest]:
                    raise ValueError(f"shape choice differs from frozen calibration: {name}")
            for (method, key), values in times.items():
                value = median(values)
                if abs(Decimal(saved[method+"_"+key])-value) > Decimal("1e-9"):
                    raise ValueError(f"median mismatch: {name}/{method}/{key}")
                saved[method+"_"+key] = value
            best = min(saved[p+"_ms"] for p in FIXED)
            if abs(Decimal(saved["best3_ms"])-best) > Decimal("1e-9"):
                raise ValueError(f"wrong comparator: {name}")
            saved["best3_ms"] = best
            audited.append(saved)
        if next(reader, None) is not None:
            raise ValueError("extra timing rows")
    print(f"Verified {len(cases)} cases x {info['rounds']} rounds x {len(methods)} plans")
    return audited


def report(label, cases):
    if not cases:
        return
    print(f"\n{label}: {len(cases)} inputs, {len({shape(r) for r in cases})} shapes")
    print("method      total_ms  plan_us   G/8/32   median%     P95%  >10%  max_ms  choice_ms  same_plan_ms")
    methods = WITH_SHORT_DOT if "short_dot_selected" in cases[0] else METHODS
    for method in methods:
        chosen = Counter(r[method+"_selected"] for r in cases)
        counts = "/".join(str(chosen[p]) for p in FIXED)
        plan = sum(r[method+"_planning_us"] for r in cases)
        times = [r[method+"_ms"] for r in cases]
        losses = [v-r["best3_ms"] for v, r in zip(times, cases)]
        ratios = sorted(100*d/r["best3_ms"] for d, r in zip(losses, cases))
        p95 = ratios[ceil(len(cases)*.95)-1]
        choice = sum(r[r[method+"_selected"]+"_ms"]-r["best3_ms"] for r in cases)
        gap = sum(losses)-choice
        print(f"{method:<11} {sum(times):8.3f} {plan:8.2f} {counts:>8} {median(ratios):9.3f}"
              f" {p95:8.3f} {sum(d > 10 for d in ratios):5} {max(losses):7.3f} {choice:10.3f} {gap:13.3f}")
    print("auto minus auto_hist at identical plans. Positive values favor auto_hist.")
    for plan in ("global", "group8"):
        members = [r for r in cases if r["auto_selected"] == plan]
        if members:
            wall = sum(r["auto_ms"]-r["auto_hist_ms"] for r in members)
            host = sum(r["auto_planning_us"]-r["auto_hist_planning_us"] for r in members)
            print(f"{plan} n={len(members)}, wall={wall:.6f} ms, planning={host:.3f} us")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--calibration", type=Path, default=(
        HERE/"../../experiments/results/timings/sc27-a100-variants-20261222/results/partition/rounds.csv"))
    args = parser.parse_args()
    table = calibration_table(args.calibration)
    cases = verify(args.directory, table)
    report("All", cases)
    for known in (False, True):
        report("Calibration shapes" if known else "Unseen shapes",
               [r for r in cases if (shape(r) in table) == known])
    for skinny in (False, True):
        report("M:N aspect >= 8" if skinny else "M:N aspect < 8",
               [r for r in cases if (max(shape(r)[:2]) >= 8*min(shape(r)[:2])) == skinny])
    for split in sorted({r["split"] for r in cases}):
        report(split, [r for r in cases if r["split"] == split])


if __name__ == "__main__":
    main()
