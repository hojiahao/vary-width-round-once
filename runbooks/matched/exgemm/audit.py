"""Audit the paired A100 ExGEMM repeats and print case-median totals."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import median


OURS = ["global", "auto_hist", "short_dot"]
ALL = ["ee4", "ee6", "ee8", "fpe3", "fpe4", "fpe6", "fpe8", "superacc"]


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def audit(folder, manifest, cases, rounds, original, previous, control):
    info = json.loads((folder / "provenance.json").read_text())
    peers = ALL if len(cases) == 3 else ["ee6", "ee8"]
    methods = OURS + peers
    rng = random.Random(info["seed"])
    rng.shuffle(cases)
    if (cases != info["cases"] or info["rounds"] != rounds or info["methods"] != methods
            or info["manifest_sha256"] != hashlib.sha256(manifest.read_bytes()).hexdigest()
            or info.get("port") != (None if original else "local-round-to-even")):
        raise ValueError(f"provenance mismatch in {folder}")
    for field in ("upstream", "seed", "cuda_bus", "opencl_index", "build"):
        if info[field] != control[field]:
            raise ValueError(f"unexpected {field} in {folder}")
    for name in peers:
        flags = info["options"][name]
        if flags != control["options"][name] or "relaxed" in flags or "-cl-mad" in flags:
            raise ValueError(f"unexpected floating-point options in {folder}")
    for name, digest in control["sources"].items():
        if name not in {"run.py", "upstream.sha256"} and info["sources"][name] != digest:
            raise ValueError(f"runner changed in {folder}: {name}")

    rows = read_rows(folder / "rounds.csv")
    if len(rows) != len(cases) * len(methods) * rounds:
        raise ValueError(f"missing or extra measurements in {folder}")
    sequence = iter(rows)
    totals = []
    for case in cases:
        label = case["case"]
        times = {m: [] for m in methods}
        for rep in range(rounds):
            order = methods.copy()
            rng.shuffle(order)
            for index, method in enumerate(order):
                row = next(sequence)
                if (row["case"], int(row["rep"]), int(row["position"]), row["method"]) != (
                        label, rep, index, method):
                    raise ValueError(f"launch order mismatch at {row}")
                if (any(row[key] != case[key] for key in ("m", "n", "k"))
                        or row["checked"] != case["references"]
                        or int(row["full_checked"]) != int(case["m"]) * int(case["n"])):
                    raise ValueError(f"incorrect coverage at {row}")
                expected = previous[label, method] if original else (0, 0)
                if (int(row["mismatches"]), int(row["full_mismatches"])) != expected:
                    raise ArithmeticError(f"unexpected bit comparison at {row}")
                duration = float(row["ms"])
                if not math.isfinite(duration) or duration <= 0:
                    raise ArithmeticError(f"invalid timing at {row}")
                times[method].append(duration)
        medians = {m: median(v) for m, v in times.items()}
        totals.append((medians["auto_hist"], min(medians[p] for p in peers)))
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="original sc27-runpod-20261223 directory")
    parser.add_argument("results", type=Path, help="sc27-a100-exgemm-20261225 directory")
    args = parser.parse_args()
    previous = {(r["case"], r["method"]): (int(r["max_mismatches"]), int(r["max_full_mismatches"]))
                for r in read_rows(args.archive / "xs1024/summary.csv")}
    root = args.results
    control = json.loads((root / "upstream1024/provenance.json").read_text())
    print("order,cases,rounds,auto_hist_ms,fastest_local_port_per_case_ms,ratio")
    for side, rounds in [(1024, 11), (2048, 5), (4096, 5)]:
        manifest = root / f"square{side}.csv"
        cases = read_rows(manifest)
        registered = read_rows(args.archive / f"big/square{side}.csv")
        if sorted(cases, key=lambda r: r["case"]) != sorted(registered, key=lambda r: r["case"]):
            raise ValueError(f"unregistered input in {manifest}")
        if side == 1024:
            audit(root / "upstream1024", manifest, cases.copy(), 3, True, previous, control)
            groups = [("strict1024", cases)]
        else:
            groups = [("strict_" + case["case"], [case]) for case in cases]
        pairs = []
        for folder, group in groups:
            pairs.extend(audit(root / folder, manifest, group, rounds, False, previous, control))
        ours, peer = map(sum, zip(*pairs))
        print(f"{side},{len(cases)},{rounds},{ours:.6f},{peer:.6f},{peer/ours:.4f}")


if __name__ == "__main__":
    main()
