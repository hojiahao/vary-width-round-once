"""Summarize planner changes and timing variability on a fixed set of products."""
import argparse
import csv
from pathlib import Path
from random import Random
from statistics import median, quantiles


def measurements(folder):
    # Run the bundle audit first to verify the identities and numerical checks.
    with (folder / "summary.csv").open(newline="") as source:
        cases = {row["case"]: row for row in csv.DictReader(source)}
    arms = ("group32", "original", "repaired")
    blocks = {case: {name: {} for name in arms} for case in cases}
    with (folder / "rounds.csv").open(newline="") as source:
        for row in csv.DictReader(source):
            if row["method"] == "uniform":
                continue
            times = blocks[row["case"]][row["method"]]
            rep = int(row["rep"])
            if rep in times or int(row["mismatches"]) or int(row["full_mismatches"]):
                raise ValueError("invalid pair in " + row["case"])
            times[rep] = float(row["ms"])
    if len(cases) != 212 or "fiji_100" not in cases:
        raise ValueError("expected the full matched study")
    for case in sorted(cases):
        row = cases[case]
        if row["old_plan"] != row["new_plan"]:
            print("Route changed", case, row["old_plan"], "to", row["new_plan"])
        for arm, times in blocks[case].items():
            if set(times) != set(range(11)) or median(times.values()) != float(row[arm]):
                raise ValueError(f"incomplete or inconsistent timings for {case} {arm}")
        yield case, [[blocks[case][name][i] for i in range(11)] for name in arms]


def compare(folder, draws=10000):
    # Resample whole rounds within each input. The same draw indexes all arms.
    # Keep the isolated case last so both reports use identical draws elsewhere.
    blocks = sorted(measurements(folder), key=lambda pair: pair[0] == "fiji_100")
    random = Random(826314)
    observed = [0.0] * 3
    totals = [[0.0] * draws for _ in observed]
    for count, (_, arms) in enumerate(blocks, 1):
        for j, times in enumerate(arms):
            observed[j] += median(times)
        for b in range(draws):
            indexes = random.choices(range(11), k=11)
            for series, times in zip(totals, arms):
                series[b] += median([times[i] for i in indexes])
        if count in (211, 212):
            for j, name in enumerate(("group32", "original")):
                saving = 100 * (1 - observed[2] / observed[j])
                samples = [100 * (1 - new / base) for new, base in zip(totals[2], totals[j])]
                percentiles = quantiles(samples, n=40, method="inclusive")
                print(f"{count} products vs {name}, saved {saving:.4f}% "
                      f"[{percentiles[0]:.4f}, {percentiles[-1]:.4f}]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="results/recheck in the paired bundle")
    compare(parser.parse_args().folder)
