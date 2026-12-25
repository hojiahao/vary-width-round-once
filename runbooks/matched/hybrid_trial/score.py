"""Check the complete paired log against the input manifest before aggregation."""
import argparse
import csv
import json
import math
from pathlib import Path
import random
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hybrid import METHODS, SEED, audit, digest


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def check_rows(run, manifest):
    config = json.loads((run/"provenance.json").read_text())
    cases = read(manifest)
    rng = random.Random(SEED)
    rng.shuffle(cases)
    if (not cases or cases != config["cases"] or config["manifest"] != digest(manifest)
            or config["seed"] != SEED or tuple(config["methods"]) != METHODS
            or config["rounds"] != 11):
        raise ValueError("input, seed, budget or arm drift")
    frozen = {c["case"]: c for c in cases}
    medians = read(run/"case-medians.csv")
    if len(frozen) != len(cases) or [c["case"] for c in medians] != list(frozen):
        raise ValueError("case names or order changed")
    records = iter(read(run/"rounds.csv"))
    for case in medians:
        name = case["case"]
        spec = frozen[name]
        m, n, k = (int(spec[x]) for x in ("m", "n", "k"))
        if any(case[x] != v for x, v in spec.items()) or int(case["outputs"]) != m*n:
            raise ValueError(f"changed case {name}")
        is_gram = int(case["is_gram"])
        if is_gram not in (0, 1) or ("pair" in spec and is_gram != (spec["pair"] == "gram")):
            raise ValueError(f"bad Gram label {name}")
        samples = {method: [] for method in METHODS}
        for rep in range(config["rounds"]):
            order = list(METHODS)
            rng.shuffle(order)
            rows = {}
            for position, method in enumerate(order):
                row = next(records, None)
                if (not row or row["method"] != method or row["case"] != name
                        or int(row["position"]) != position or int(row["rep"]) != rep
                        or any(row[x] != spec[x] for x in ("m", "n", "k"))
                        or int(row["full_checked"]) != m*n or row["checked"] != spec["references"]
                        or int(row["mismatches"]) or int(row["full_mismatches"])
                        or row["selected"] != case[method+"_selected"]):
                    raise ValueError(f"incomplete, mismatched or reordered record {name} {rep} {method}")
                elapsed = float(row["ms"])
                if not math.isfinite(elapsed) or elapsed <= 0:
                    raise ValueError("invalid duration")
                row["identity_check"] = int(row["identity_check"])
                if row["selected"] in ("tiled", "gram"):
                    row["replayed"] = int(row["replayed"])
                    if not 0 <= row["replayed"] <= m*n:
                        raise ValueError("invalid EFT count")
                elif row["replayed"] or row["selected"] not in ("global", "group32", "group8"):
                    raise ValueError(f"invalid residue path for {name} {method}")
                # histogram_plan evaluates both widths. The short layout selector
                # evaluates 32 only, and inherits histogram_plan above K=256.
                histogram = method == "hist32" or (k > 256 and method in ("layout", "shape", "hybrid"))
                if row["selected"] == "group8" and not histogram:
                    raise ValueError(f"unexpected 8-bit grouping in {name} {method}")
                if histogram and m*n*k < 64000000 and row["selected"] != "global":
                    raise ValueError(f"small histogram product left uniform path in {name} {method}")
                rows[method] = row
                samples[method].append(elapsed)
            audit(rows, m, n, k, 1 if m != n else 0 if is_gram else 2)
            for method in ("tiled", "hybrid"):
                if str(rows[method]["replayed"]) != case[method+"_replays"]:
                    raise ValueError("replay count drift")
        for method in METHODS:
            key = method+"_ms"
            case[key] = float(case[key])
            if case[key] != median(samples[method]):
                raise ValueError(f"median mismatch for {name} {method}")
    if next(records, None) is not None:
        raise ValueError("extra trial")
    return medians


def show(label, rows):
    totals = {method: sum(row[method+"_ms"] for row in rows) for method in METHODS}
    ratios = [row["layout_ms"]/row["hybrid_ms"] for row in rows]
    print(label, len(rows), "sums_ms", {m: round(t, 6) for m, t in totals.items()},
          "layout/hybrid", round(totals["layout"]/totals["hybrid"], 4),
          "median_ratio", round(median(ratios), 4), "wins", sum(v > 1 for v in ratios))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    rows = check_rows(args.run, args.manifest)
    show("all", rows)
    for key in ("split", "representation", "distribution", "pair", "k", "hybrid_selected"):
        if key in rows[0]:
            for value in sorted({r[key] for r in rows}):
                show(f"{key}={value}", [r for r in rows if r[key] == value])
