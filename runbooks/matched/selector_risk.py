"""Audit the frozen two-plan selector against three matched fixed plans on A100.

Run with python3 -IB selector_risk.py [--results PATH] [--trial b4 --trial joint].
PATH is the experiments/results directory. Each case contributes one median of
11 resident calls. Automatic timings include online planning. The same-plan
difference also captures measurement noise and other dispatch differences.
Odd/even replay holds out repetitions of known inputs and excludes profiling.
Regret is 100 * (time / best3 - 1) per case. Aggregate regret uses sums of
medians. Tail and positive loss sum excess time on cases above 10% and 0%
regret respectively. The worst case is ranked by relative regret.
"""
import argparse
import csv
from collections import Counter
from decimal import Decimal
from math import ceil
from pathlib import Path
from statistics import median


HERE = Path(__file__).resolve().parent
FIXED = ("global", "group8", "group32")
ROUNDS = range(11)
TRIALS = {
    "auto": ("buckets/auto-v1.csv", "buckets/auto-v2.csv", "buckets/auto-shape.csv"),
    "b4": ("sc27-a100-20261222/results/factorial/rounds.csv",),
    "joint": ("sc27-a100-variants-20261222/results/partition/rounds.csv",),
}


def read_manifest(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    manifest = {row["case"]: row for row in rows}
    families = Counter(row["distribution"] for row in rows)
    if len(manifest) != 51 or families != {"plain": 17, "rowscaled": 17, "sparsehard": 17}:
        raise ValueError(f"Expected 51 distinct matched cases in {path}")
    return manifest


def load(root, trial, manifest):
    prefix = "" if trial == "auto" else trial + "_"
    methods = {prefix + plan: plan for plan in FIXED}
    methods[trial] = "selector"
    times = {case: {plan: {} for plan in methods.values()} for case in manifest}
    selected = {}
    for source in TRIALS[trial]:
        with (root / source).open(newline="") as stream:
            for row in csv.DictReader(stream):
                if row["method"] not in methods:
                    continue
                case, plan, rep = row["case"], methods[row["method"]], int(row["rep"])
                where = f"{source}, {case}, {plan}, round {rep}"
                if case not in manifest or any(row[k] != manifest[case][k] for k in ("m", "n", "k")):
                    raise ValueError(f"Unexpected input at {where}")
                if int(row["checked"]) != 512 or int(row["mismatches"]):
                    raise ValueError(f"Invalid reference checks at {where}")
                if trial == "auto":
                    if int(row["nonfinite_mismatches"]) or int(row["max_finite_ulp"]):
                        raise ValueError(f"Incorrect output at {where}")
                else:
                    size = int(row["m"]) * int(row["n"])
                    if int(row["full_checked"]) != size or int(row["full_mismatches"]) or int(row["fallbacks"]):
                        raise ValueError(f"Invalid full comparison or unexpected wide path at {where}")
                actual = row["selected"]
                expected = selected.setdefault(case, actual) if plan == "selector" else plan
                if actual != expected or (plan == "selector" and actual not in FIXED[:2]):
                    raise ValueError(f"Inconsistent plan at {where}")
                ms = Decimal(row["ms"])
                samples = times[case][plan]
                if not ms.is_finite() or ms <= 0 or rep in samples or rep not in ROUNDS:
                    raise ValueError(f"Invalid timing or repetition at {where}")
                samples[rep] = ms
    for case, plans in times.items():
        for plan, samples in plans.items():
            if len(samples) != len(ROUNDS):
                raise ValueError(f"Incomplete repetitions for {trial}, {case}, {plan}")
    return times, selected


def case_times(plans, selected):
    values = {plan: median(samples.values()) for plan, samples in plans.items()}
    values["chosen"] = values[selected]
    values["best2"] = min(values[plan] for plan in FIXED[:2])
    values["best3"] = min(values[plan] for plan in FIXED)
    held_out = []
    for fit, test in ((ROUNDS[::2], ROUNDS[1::2]), (ROUNDS[1::2], ROUNDS[::2])):
        choice = min(FIXED, key=lambda plan: median(plans[plan][rep] for rep in fit))
        held_out.extend(plans[choice][rep] for rep in test)
    values["odd_even"] = median(held_out)
    return values


def risk(rows, plan):
    # Keep signed regrets. A measured selector call can beat every fixed median.
    losses = {case: row[plan] - row["best3"] for case, row in rows.items()}
    percent = {case: 100 * loss / rows[case]["best3"] for case, loss in losses.items()}
    ranked = sorted(percent.values())
    p95 = ranked[ceil(0.95 * len(ranked)) - 1]
    tail = [case for case, value in percent.items() if value > 10]
    worst = max(percent, key=percent.get)
    gap = sum(losses.values())
    positive = sum(max(loss, 0) for loss in losses.values())
    aggregate = 100 * gap / sum(row["best3"] for row in rows.values())
    print(f"{plan:9} {median(ranked):9.4f} {p95:9.4f} {percent[worst]:9.4f} {len(tail):5}"
          f" {sum(losses[c] for c in tail):11.6f} {positive:11.6f} {gap:11.6f}"
          f" {aggregate:10.4f} {losses[worst]:11.6f} {worst}")


def compare(label, rows):
    differences = [row["group32"] - row["selector"] for row in rows]
    won = [delta for delta in differences if delta > 0]
    lost = [-delta for delta in differences if delta < 0]
    baseline = sum(row["group32"] for row in rows)
    net = sum(differences)
    print(f"{label:22} {len(rows):3} {len(won):4} {len(lost):6} {sum(won):11.6f}"
          f" {sum(lost):11.6f} {net:11.6f} {100 * net / baseline:9.4f}")


def report(trial, times, selected, manifest):
    rows = {case: case_times(plans, selected[case]) for case, plans in times.items()}
    totals = {key: sum(row[key] for row in rows.values()) for key in next(iter(rows.values()))}
    print(f"\n{trial}   n={len(rows)}   rounds={len(ROUNDS)}   sum of case medians (ms)")
    print("  ".join(f"{key}={value:.6f}" for key, value in totals.items()))
    hits2 = sum(row["chosen"] == row["best2"] for row in rows.values())
    hits3 = sum(row["chosen"] == row["best3"] for row in rows.values())
    counts = Counter(selected.values())
    print(f"Selected global/group8={counts['global']}/{counts['group8']}   best2 hits={hits2}   best3 hits={hits3}")
    print(f"Selector minus best3 (ms) = {totals['selector'] - totals['chosen']:.6f} same-plan excess"
          f" + {totals['chosen'] - totals['best2']:.6f} two-plan choice loss"
          f" + {totals['best2'] - totals['best3']:.6f} candidate-set gap")
    for plan in FIXED[:2]:
        excess = sum(row["selector"] - row["chosen"] for case, row in rows.items() if selected[case] == plan)
        print(f"Same-plan excess when selecting {plan} (ms) = {excess:.6f}")
    print("Regret vs per-case best3. Tail is strictly above 10%. P95 uses nearest rank.")
    print("plan        median%      p95%      max%  tail     tail_ms positive_ms      net_ms"
          " aggregate%    worst_ms worst_case")
    for plan in ("selector", "group32"):
        risk(rows, plan)
    print("Time saved by selector vs fixed 32. Each omission removes all families and seeds of that shape.")
    print("sample                   n wins losses    saved_ms     lost_ms      net_ms      net%")
    compare("all", list(rows.values()))
    for family in ("plain", "rowscaled", "sparsehard"):
        compare(family, [row for case, row in rows.items() if manifest[case]["distribution"] == family])
    shapes = {case: tuple(int(row[k]) for k in ("m", "n", "k")) for case, row in manifest.items()}
    for shape in sorted(set(shapes.values())):
        compare("omit " + "x".join(map(str, shape)), [row for case, row in rows.items() if shapes[case] != shape])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=(HERE / "../../experiments/results/timings").resolve())
    parser.add_argument("--manifest", type=Path, default=HERE / "matched-inputs.csv")
    parser.add_argument("--trial", action="append", choices=TRIALS, help="repeat to select trials, default all")
    args = parser.parse_args()
    manifest = read_manifest(args.manifest)
    for trial in args.trial or TRIALS:
        times, selected = load(args.results, trial, manifest)
        report(trial, times, selected, manifest)


if __name__ == "__main__":
    main()
