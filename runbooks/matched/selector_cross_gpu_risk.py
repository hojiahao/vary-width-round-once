"""Reproduce the six-device matched totals and compare per-input slowdowns.

Run with nice -n 19 python3 -IB selector_cross_gpu_risk.py [--results PATH].
PATH is the experiments/results directory. The same 51 inputs recur across GPUs.
The shape table picks one fixed plan per GPU and (M,N,K) in hindsight, using
all families and seeds of that shape. No profiling cost is charged to the table.
Odd/even replay holds out timing rounds of these same inputs. The thresholds
describe this measured suite and were chosen after examining the results.
"""
import argparse
import csv
import sys
from collections import Counter, defaultdict
from decimal import Decimal
from math import ceil
from pathlib import Path
from statistics import median


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # Make sibling modules available in isolated mode.
from run_matched import SPLITS, validate_case_rows
from selector_risk import FIXED, ROUNDS, TRIALS, case_times, read_manifest


RUNS = {
    "a100": ("buckets",),
    "h100": ("h100-20261204/results/matched51",),
    "h200": ("h200-20261204/matched/results/matched51",),
    "b200": ("b200-20261204/results/matched51",),
    "b300": ("b300-20261204/matched51",),
    "rtxpro6000": ("rtxpro6000-20261204/core/results/matched51",
                   "rtxpro6000-20261204/core/results/matched51-repeat"),
}
POLICIES = ("group32", "shape", "selector")
THRESHOLDS = (5, 10, 15)


def load_process(root, directory, manifest, choices):
    paths = TRIALS["auto"] if directory == "buckets" else [
        f"{directory}/{split}.csv" for split in SPLITS
    ]
    times = {case: {plan: {} for plan in (*FIXED, "selector")} for case in manifest}
    for split, path in zip(SPLITS, paths):
        cases = [row for row in manifest.values() if row["split"] == split]
        for row in validate_case_rows(root / path, cases):
            case, plan = row["case"], row["method"]
            if plan == "auto":
                plan = "selector"
                if choices.setdefault(case, row["selected"]) != row["selected"]:
                    raise ValueError(f"Frozen choice differs at {path}, {case}")
            times[case][plan][int(row["rep"])] = Decimal(row["ms"])
    rows = {}
    for case, plans in times.items():
        values = case_times(plans, choices[case])
        # The archived figure sums fold medians. case_times pools held-out
        # observations before taking a median for the per-input risk analysis.
        values["split32"] = values["split_best"] = Decimal(0)
        for parity in (0, 1):
            train, test = ROUNDS[parity::2], ROUNDS[1 - parity::2]
            choice = min(FIXED, key=lambda plan: median(plans[plan][r] for r in train))
            values["split32"] += median(plans["group32"][r] for r in test)
            values["split_best"] += median(plans[choice][r] for r in test)
        rows[case] = values
    return rows


def device_rows(processes, shapes):
    # Compute best3 and odd_even within each process before averaging RTX runs.
    rows = {}
    groups = defaultdict(list)
    for case, shape in shapes.items():
        row = {key: sum(run[case][key] for run in processes) / len(processes)
               for key in processes[0][case]}
        rows[case] = row
        groups[shape].append(row)
    for group in groups.values():
        choice = min(FIXED, key=lambda plan: sum(row[plan] for row in group))
        for row in group:
            row["shape"] = row[choice]
    return rows


def check_display(device, rows, reference):
    totals = {key: sum(row[key] for row in rows.values()) for key in next(iter(rows.values()))}
    fixed = totals["group32"]
    expected = {
        "fixed32_ms": fixed,
        "measured_selector_ms": totals["selector"],
        "hindsight_three_fixed_plans_ms": totals["best3"],
        "selector_saved_pct": 100 * (1 - totals["selector"] / fixed),
        "hindsight_saved_pct": 100 * (1 - totals["best3"] / fixed),
        "split_round_saved_pct": 100 * (1 - totals["split_best"] / totals["split32"]),
    }
    for field, measured in expected.items():
        if abs(measured - Decimal(reference[field])) > Decimal("0.0000005"):
            raise ValueError(f"{device} {field}: computed {measured}, archived {reference[field]}")
    print(f"{device:11} {fixed:11.6f} {totals['shape']:11.6f} {totals['selector']:11.6f}"
          f" {totals['best3']:11.6f} {expected['selector_saved_pct']:10.4f}"
          f" {100 * (1 - totals['selector'] / totals['shape']):10.4f}")


def p95(values):
    return sorted(values)[ceil(0.95 * len(values)) - 1]


def report(devices, shapes, baseline):
    print(f"\nReference: {baseline}. Signed per-input slowdown (%), nearest-rank P95.")
    print("GPU         policy      median      P95      max  >5 >10 >15   excess_ms  worst case")
    counts = Counter()
    tail_shapes = defaultdict(Counter)
    sensitivity = {}
    for device, rows in devices.items():
        regrets = {}
        for plan in POLICIES:
            losses = {case: row[plan] - row[baseline] for case, row in rows.items()}
            regret = {case: 100 * loss / rows[case][baseline] for case, loss in losses.items()}
            regrets[plan] = regret
            values = list(regret.values())
            worst = max(regret, key=regret.get)
            tail = [sum(x > threshold for x in values) for threshold in THRESHOLDS]
            for threshold, n in zip(THRESHOLDS, tail):
                counts[plan, threshold] += n
            tail_shapes[plan].update(shapes[case] for case, pct in regret.items() if pct > 10)
            print(f"{device:11} {plan:9} {median(values):8.3f} {p95(values):8.3f}"
                  f" {regret[worst]:8.3f} {tail[0]:3} {tail[1]:3} {tail[2]:3}"
                  f" {losses[worst]:10.6f}  {worst}")
        gaps = []
        for omitted in sorted(set(shapes.values())):
            keep = [case for case, shape in shapes.items() if shape != omitted]
            fixed = p95([regrets["group32"][case] for case in keep])
            auto = p95([regrets["selector"][case] for case in keep])
            gaps.append(fixed - auto)
        sensitivity[device] = min(gaps), max(gaps)
    print("Excess ms refers to the case with greatest percentage slowdown.")
    print(f"{len(shapes) * len(devices)} device-input pairs. Counts >5 / >10 / >15%, then >10% by shape:")
    for plan in POLICIES:
        totals = " / ".join(str(counts[plan, threshold]) for threshold in THRESHOLDS)
        by_shape = "  ".join(f"{shape}={count}" for shape, count in tail_shapes[plan].most_common())
        print(f"{plan:9} {totals:16} {by_shape}")
    print("Omitting one entire shape at a time, P95 fixed32 minus P95 selector (percentage points):")
    print("  ".join(f"{device}=[{lo:.3f}, {hi:.3f}]" for device, (lo, hi) in sensitivity.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=(HERE / "../../experiments/results/timings").resolve())
    parser.add_argument("--manifest", type=Path, default=HERE / "matched-inputs.csv")
    parser.add_argument("--display", type=Path, default=HERE / "six-device-display.csv")
    args = parser.parse_args()
    manifest = read_manifest(args.manifest)
    shapes = {case: "x".join(row[k] for k in ("m", "n", "k")) for case, row in manifest.items()}
    with args.display.open(newline="") as stream:
        records = list(csv.DictReader(stream))
    display = {row["device"]: row for row in records}
    if len(records) != len(RUNS) or display.keys() != RUNS.keys():
        raise ValueError(f"Expected one record for each of {list(RUNS)} in {args.display}")
    devices, choices = {}, {}
    print("Sums of case medians (ms). Last two columns: selector savings over fixed 32 and shape table (%).")
    print("GPU             fixed32       shape    selector       best3    vs32(%) vsShape(%)")
    for device, directories in RUNS.items():
        processes = [load_process(args.results, path, manifest, choices) for path in directories]
        devices[device] = device_rows(processes, shapes)
        check_display(device, devices[device], display[device])
    print("Verified six deterministic columns per GPU against the display table. Bootstrap intervals excluded.")
    for baseline in ("best3", "odd_even"):
        report(devices, shapes, baseline)


if __name__ == "__main__":
    main()
