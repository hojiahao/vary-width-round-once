"""Replay trial order and compare eligible subsets, from local logs only."""
import argparse
import csv
import json
import math
from pathlib import Path
import random
from statistics import median


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def check(run):
    log = json.loads((run/"provenance.json").read_text())
    arms = log["methods"]
    cases = log["cases"]
    budget = 7 if all(c["split"] == "sq-1223" for c in cases) else 11
    if not cases or log["rounds"] != budget or log["seed"] != 47219 or len(arms) != len(set(arms)):
        raise ValueError("round or seed drift")
    if len({c["case"] for c in cases}) != len(cases):
        raise ValueError("repeated input")
    internal = ["global", "group32", "layout", "hybrid"]
    if "block" in arms:
        internal.append("block")
    supported = [name for name, data in log["config"].items() if "unsupported" not in data]
    if arms != internal+["g20fast", "g20accurate", "nearsum"]+supported:
        raise ValueError("unexpected method list")
    rng = random.Random(log["seed"])
    indices = list(range(len(cases)))
    rng.shuffle(indices)
    measurements = iter(read(run/"rounds.csv"))
    summary = iter(read(run/"summary.csv"))
    times = {a: {} for a in arms}
    for case in cases:
        name = case["case"]
        m, n, k = (int(case[x]) for x in ("m", "n", "k"))
        samples = {arm: [] for arm in arms}
        for rep in range(log["rounds"]):
            order = list(arms)
            rng.shuffle(order)
            for pos, arm in enumerate(order):
                row = next(measurements, None)
                if (row is None or row["case"] != name or row["method"] != arm
                        or any(case[x] != row[x] for x in ("m", "n", "k"))
                        or int(row["rep"]) != rep or int(row["position"]) != pos
                        or int(row["full_checked"]) != m*n or row["checked"] != case["references"]
                        or not 0 <= int(row["mismatches"]) <= int(row["checked"])
                        or not 0 <= int(row["full_mismatches"]) <= m*n
                        or not 0 < float(row["ms"]) < math.inf):
                    raise ValueError(f"invalid call {name} {arm} {rep}")
                if arm not in internal and row["selected"] != arm:
                    raise ValueError(f"unexpected external dispatch {name}")
                samples[arm].append(row)
            if "block" in samples:
                for key in ("selected", "identity_check", "replayed"):
                    if samples["hybrid"][-1][key] != samples["block"][-1][key]:
                        raise ValueError(f"selection changed on {name}")
        for arm, rows in samples.items():
            entry = next(summary, None)
            exact = max(int(r["mismatches"]) for r in rows)
            full = max(int(r["full_mismatches"]) for r in rows)
            elapsed = median(float(r["ms"]) for r in rows)
            eligible = not (exact or full)
            if (not entry or entry["case"] != name or entry["method"] != arm
                    or int(entry["rounds"]) != len(rows) or float(entry["median_ms"]) != elapsed
                    or int(entry["max_full_mismatches"]) != full or int(entry["max_mismatches"]) != exact
                    or int(entry["eligible"]) != eligible or (arm in internal and not eligible)
                    or {r["selected"] for r in rows} != {entry["selected"]}):
                raise ValueError(f"eligibility or timing drift at {name} {arm}")
            if eligible:
                times[arm][name] = elapsed
    if next(summary, None) or next(measurements, None):
        raise ValueError("trailing records")
    return times


def report(run):
    times = check(run)
    target = "block" if "block" in times else "hybrid"
    print(run, "vs", target, "eligible/total, paired times (ms), target wins, speedup")
    for arm, data in times.items():
        if arm == target:
            continue
        paired = sum(times[target][name] for name in data)
        wins = sum(times[target][name] < ms for name, ms in data.items())
        print(arm, f"{len(data)}/{len(times[target])}", round(sum(data.values()), 6),
              round(paired, 6), wins, round(sum(data.values())/paired, 4) if paired else "n/a")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    for directory in parser.parse_args().runs:
        report(directory)
