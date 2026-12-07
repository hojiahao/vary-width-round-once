"""Rebuild SC Table 7 from the original four- and five-policy application CSVs."""

import argparse
import csv
import math
from pathlib import Path
from statistics import median


HERE = Path(__file__).resolve().parent
METHODS = ("uniform", "group8", "group32", "auto-mixed")
INPUTS = {
    "PPE3594": ("eigen/PPE3594-timings.csv", "s", 1000),
    "PPE354": ("eigen/PPE354-timings.csv", "ms", 1),
    "BCSSTK14": ("bcsstk14/timings.csv", "ms", 1),
}


def load_rounds(path, case, methods):
    """Require one finite positive time per method in each of seven measured rounds."""
    rounds = {r: {} for r in range(8)}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            rep = int(row["round"])
            method = row["method"]
            ms = float(row["total_ms"])
            if (row["case"] != case or rep not in rounds or method not in methods
                    or method in rounds[rep] or not math.isfinite(ms) or ms <= 0):
                raise ValueError(f"{path}: invalid measurement in round {rep} for {method}")
            rounds[rep][method] = ms
    if any(set(trial) != set(methods) for trial in rounds.values()):
        raise ValueError(f"{path}: incomplete warmup or measured round")
    return [rounds[r] for r in range(1, 8)]


def table_rows(four_dir, five_dir):
    for case, (path, unit, scale) in INPUTS.items():
        trials = load_rounds(four_dir / path, case, METHODS)
        medians = [median(trial[m] for trial in trials) / scale for m in METHODS]
        yield [f"{case} ({unit})", *(f"{v:.3f}" for v in medians)]
    for case, (path, unit, scale) in INPUTS.items():
        trials = load_rounds(five_dir / path, case, METHODS + ("nearsum",))
        savings = [trial["nearsum"] - trial["auto-mixed"] for trial in trials]
        values = [median(trial[m] for trial in trials) / scale
                  for m in ("nearsum", "auto-mixed")]
        values.append(median(savings) / scale)
        wins = sum(delta > 0 for delta in savings)
        yield [f"{case} ({unit})", *(f"{v:.3f}" for v in values), f"{wins}/7"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--four-dir", type=Path, default=HERE.parent / "mixed-width/results")
    parser.add_argument("--five-dir", type=Path, default=HERE / "results/nearsum-a100/run")
    parser.add_argument("--tex", type=Path,
                        default=HERE.parents[1] / "papers/sc27/samples/sections/evaluation.tex")
    args = parser.parse_args()
    tex = args.tex.read_text()
    body = tex.split(r"\label{tab:a100-mixed}", 1)[1].split(r"\end{table}", 1)[0]
    expected = [row.split("&") for row in body.splitlines()
                if row.lstrip().startswith(tuple(INPUTS))]
    expected = [[cell.strip().rstrip("\\").strip() for cell in row] for row in expected]
    actual = list(table_rows(args.four_dir, args.five_dir))
    for row in actual:
        print(" | ".join(row))
    if expected != actual:
        raise SystemExit("Mismatch between reconstructed cells and manuscript table")
    print("SC Table 7: all six rows match the two original trial series.")


if __name__ == "__main__":
    main()
