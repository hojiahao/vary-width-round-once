"""Audit the matched GPU planning, scheduling and reconstruction measurements."""
import argparse
import csv
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rows(file):
    with file.open(newline="") as stream:
        yield from csv.DictReader(stream)


def timings(path, cases, methods, reps, checks):
    records = defaultdict(dict)
    for row in rows(path):
        key = row["method"], row["case"]
        rep = int(row["rep"])
        ms = float(row["ms"])
        require(rep not in records[key] and math.isfinite(ms) and ms > 0, (path, key, rep))
        require(int(row["checked"]) == checks and int(row["mismatches"]) == 0, (path, key))
        records[key][rep] = ms
    require(set(records) == {(m, c) for m in methods for c in cases}, path)
    require(all(set(r) == set(range(reps)) for r in records.values()), path)
    medians = {m: {c: median(records[m, c].values()) for c in cases} for m in methods}
    for method, measures in medians.items():
        total = math.fsum(measures.values())
        print(path.stem, method, len(cases), reps, f"{total:.6f}")
        if len(cases) == 2:
            for key, value in measures.items():
                print("   ", key, f"{value:.6f}")
    if "group32" in medians:
        joint = medians["auto-joint"]
        for name in ("global", "group32", "auto-dp"):
            if name in medians:
                ref = medians[name]
                savings = 100 * (1 - math.fsum(joint.values()) / math.fsum(ref.values()))
                wins = sum(joint[c] < ref[c] for c in cases)
                print("joint vs", name, f"{wins}/{len(cases)} wins, {savings:.4f}% saved")
    return medians


def shape_sensitivity(manifest, medians):
    """Omit all seeds and distributions of a shape together."""
    families, shapes = defaultdict(set), defaultdict(set)
    for row in rows(manifest):
        case = row["case"]
        families[row["distribution"]].add(case)
        shapes[row["m"], row["n"], row["k"]].add(case)
    cases = set(medians["auto-joint"])
    require(len(shapes) == 10 and len(families) == 3, manifest)
    require(all(len(group) == 17 for group in families.values()), manifest)
    require(set.union(*shapes.values()) == cases, manifest)

    def savings(subset):
        adaptive = math.fsum(medians["auto-joint"][c] for c in subset)
        fixed = math.fsum(medians["group32"][c] for c in subset)
        return 100 * (1 - adaptive / fixed)

    for family, group in sorted(families.items()):
        print("vs fixed 32", family, f"{savings(group):.4f}% saved")
    reduced = [savings(cases - group) for group in shapes.values()]
    print("omit one shape vs fixed 32", f"{min(reduced):.4f}% to {max(reduced):.4f}%")


def all_outputs(path, cases):
    observed = defaultdict(set)
    outputs = {}
    for row in rows(path):
        case = row["case"]
        require(int(row["mismatches"]) == 0 and int(row["independent_checks"]) > 0, row)
        key = row["method"], int(row["forced_q"])
        require(key not in observed[case], row)
        observed[case].add(key)
        require(outputs.setdefault(case, int(row["outputs"])) == int(row["outputs"]), case)
    expected = {("joint", 0), ("prefix", 0), ("concurrent", 0),
                ("truncated", 18), ("truncated", 20), ("truncated", 22)}
    require(observed.keys() == cases and all(s == expected for s in observed.values()), path)
    print(path.name, len(cases), "inputs,", sum(outputs.values()), "elements per variant")


def main(root):
    inputs = {row["case"] for row in rows(root / "inputs.csv")}
    hot = {row["case"] for row in rows(root / "hot-inputs.csv")}
    require(len(inputs) == 51 and len(hot) == 6 and hot < inputs, root)
    base = ["global", "group32", "auto-joint"]
    methods = base + ["auto-dp", "auto-prefix", "auto-repair"]
    for name in ("planning", "repeated"):
        if name == "planning" or (root / f"{name}.csv").exists():
            medians = timings(root / f"{name}.csv", inputs, methods, 11, 512)
            if name == "planning":
                shape_sensitivity(root / "inputs.csv", medians)
            log = (root / f"{name}.log").read_text()
            trials = re.findall(r"winner=(-?\d+) cap=(\d+) setup_ms=([\d.]+)", log)
            if trials:
                print("setup ms", round(math.fsum(float(x) for _, _, x in trials), 3),
                      "truncation choices", Counter(int(q) for q, cap, _ in trials if int(cap)))
    full_audit = inputs.copy()
    squares = {"plain8192", "rowscaled8192"}
    wide = {"wide128", "wide317", "wide384"}
    if (root / "wide.csv").exists():
        full_audit.update(wide | {"odd"} | squares)
    all_outputs(root / "whole.csv", full_audit)
    if (root / "whole8.csv").exists():
        all_outputs(root / "whole8.csv", squares)
    if (root / "large8192.csv").exists():
        timings(root / "large8192.csv", squares, base + ["auto-repair"], 7, 1024)
        for n, reps in [(16384, 5), (32768, 3)]:
            timings(root / f"large{n}.csv", {f"plain{n}"}, base, reps, 1024)
    for prefix in ("", "reverse-"):
        for count in [1, 4, 8, 54]:
            timings(root / f"{prefix}batch{count}.csv", hot, ["auto-joint"], 7, 512)
        for variant in ["garner", "direct", "reciprocal", "combined", "wide", "scalar"]:
            path = root / f"{prefix}{variant}.csv"
            if path.exists():
                is_wide = variant in ("wide", "scalar")
                timings(path, wide if is_wide else inputs, ["auto-joint"], 7, 128 if is_wide else 512)
    timings(root / "overlap.csv", inputs, ["auto-joint"], 11, 512)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    main(parser.parse_args().results)
