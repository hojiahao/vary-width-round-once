"""Replay trial order and compare eligible subsets, from local logs only."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import median


def check_suite(cases):
    """All original inputs, including witness bytes, independent of suite ordering."""
    canonical = [{key: val for key, val in c.items() if val != ""} for c in cases]
    canonical.sort(key=lambda c: c["case"])
    signature = hashlib.sha256(json.dumps(canonical, sort_keys=True).encode()).hexdigest()
    if signature != "0b475a88d878e0a74df9b1754e9ae1c0a3135a97f17df1008d35d5c9fa2065bb":
        raise ValueError("212-input suite differs from the six archived manifests")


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
    if "auto-joint" in arms:
        internal.append("auto-joint")
        check_suite(cases)
        if supported != ["native", "dynamic_performant", "dynamic_eager", "fixed79_eager"]:
            raise ValueError("incomplete cuBLAS mode coverage")
        model = run.parent / "calibration/model.txt"
        if log["model_sha256"] != hashlib.sha256(model.read_bytes()).hexdigest():
            raise ValueError("calibration differs from run")
    if arms != internal+["g20fast", "g20accurate", "nearsum"]+supported:
        raise ValueError("unexpected method list")
    rng = random.Random(log["seed"])
    indices = list(range(len(cases)))
    rng.shuffle(indices)
    if "auto-joint" in arms:
        names = sorted(c["case"] for c in cases)
        if [names[i] for i in indices] != [c["case"] for c in cases]:
            raise ValueError("joint trial case order drift")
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
                if arm == "auto-joint" and row["selected"] not in ("global", "group8", "group32", "auto-joint"):
                    raise ValueError(f"unexpected joint dispatch {name}")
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
    if "auto-joint" in times:
        target = "auto-joint"
        report_joint(run, times)
    print(run, "vs", target, "eligible/total, paired times (ms), target wins, speedup")
    for arm, data in times.items():
        if arm == target:
            continue
        paired = sum(times[target][name] for name in data)
        wins = sum(times[target][name] < ms for name, ms in data.items())
        print(arm, f"{len(data)}/{len(times[target])}", round(sum(data.values()), 6),
              round(paired, 6), wins, round(sum(data.values())/paired, 4) if paired else "n/a")


def report_joint(run, times):
    """Preserve both the complete speed/accuracy tradeoff and exact-only pairs."""
    totals = {arm: [] for arm in times}
    for row in read(run/"summary.csv"):
        totals[row["method"]].append(float(row["median_ms"]))
    paired = {}
    for row in read(run/"rounds.csv"):
        key = (row["case"], row["rep"])
        paired.setdefault(key, {})[row["method"]] = float(row["ms"])
    joint = times["auto-joint"]
    with (run/"comparison.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("method", "all_cases", "all_ms", "eligible_cases", "eligible_ms",
                         "joint_paired_ms", "joint_case_wins", "joint_round_wins", "paired_rounds",
                         "sum_ratio", "median_case_ratio"))
        for arm, data in times.items():
            paired_ms = math.fsum(joint[name] for name in data)
            wins = sum(joint[name] < value for name, value in data.items())
            round_wins = sum(row["auto-joint"] < row[arm] for (case, _), row in paired.items() if case in data)
            ratios = [value / joint[name] for name, value in data.items()]
            writer.writerow((arm, len(totals[arm]), math.fsum(totals[arm]), len(data),
                             math.fsum(data.values()), paired_ms, wins, round_wins, 11*len(data),
                             math.fsum(data.values())/paired_ms if data else "",
                             median(ratios) if data else ""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    for directory in parser.parse_args().runs:
        report(directory)
