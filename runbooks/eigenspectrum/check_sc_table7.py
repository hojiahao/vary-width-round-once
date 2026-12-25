"""Rebuild SC Table 7 from the five-policy trial and report the earlier four-policy medians."""

import argparse
import csv
import math
import re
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
    """Return product and full-solve times by policy within each measured round."""
    rounds = {r: {} for r in range(8)}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            rep = int(row["round"])
            method = row["method"]
            total_ms = float(row["total_ms"])
            if case == "BCSSTK14":
                product_ms = float(row["product_ms"])
            else:
                product_ms = float(row["product1_ms"]) + float(row["product2_ms"])
            if (row["case"] != case or rep not in rounds or method not in methods
                    or method in rounds[rep]
                    or not all(math.isfinite(v) and v > 0 for v in (total_ms, product_ms))):
                raise ValueError(f"{path}: invalid measurement in round {rep} for {method}")
            rounds[rep][method] = {"product": product_ms, "solve": total_ms}
    if any(set(trial) != set(methods) for trial in rounds.values()):
        raise ValueError(f"{path}: incomplete warmup or measured round")
    return [rounds[r] for r in range(1, 8)]


def table_rows(four_dir, five_dir, rebuild_dir=None):
    for case, (path, unit, scale) in INPUTS.items():
        trials = load_rounds(four_dir / path, case, METHODS)
        medians = [median(trial[m]["solve"] for trial in trials) / scale for m in METHODS]
        yield [f"{case} ({unit})", *(f"{v:.3f}" for v in medians)]
    for case, (path, unit, scale) in INPUTS.items():
        trials = load_rounds(five_dir / path, case, METHODS + ("nearsum",))
        row = [f"{case} ({unit})"]
        for baseline in ("uniform", "nearsum"):
            for phase in ("product", "solve"):
                differences = [trial[baseline][phase] - trial["auto-mixed"][phase]
                               for trial in trials]
                row.append(f"{median(differences) / scale:.3f}")
        if rebuild_dir is not None:
            rebuilt = load_rounds(rebuild_dir / path, case, METHODS + ("nearsum",))
            savings = [trial["nearsum"]["solve"] - trial["auto-mixed"]["solve"]
                       for trial in rebuilt]
            row.append(f"{median(savings) / scale:.3f}")
        yield row


def table_cell(cell):
    value = cell.strip().rstrip("\\").strip().strip("$")
    return re.sub(r"^\\(?:saved|lost)\{([^{}]+)\}$", r"\1", value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--four-dir", type=Path, default=HERE.parent / "mixed-width/results")
    parser.add_argument("--five-dir", type=Path, default=HERE / "results/nearsum-a100/run")
    parser.add_argument("--rebuild-dir", type=Path,
                        default=HERE / "results/artifact-reproduction-a100/run")
    parser.add_argument("--tex", type=Path, help="Also compare the five-policy rows with a supplied LaTeX table")
    args = parser.parse_args()
    if args.tex is None:
        for row in table_rows(args.four_dir, args.five_dir):
            print(" | ".join(row))
        return
    tex = args.tex.read_text()
    body = tex.split(r"\label{tab:a100-mixed}", 1)[1].split(r"\end{table}", 1)[0]
    expected = [row.split("&") for row in body.splitlines()
                if row.lstrip().startswith(tuple(INPUTS))]
    expected = [[table_cell(cell) for cell in row] for row in expected]
    rebuild_dir = args.rebuild_dir if "Rebuild" in body else None
    actual = list(table_rows(args.four_dir, args.five_dir, rebuild_dir))
    for row in actual:
        print(" | ".join(row))
    # The first three rows describe the separate four-policy trial retained in the archive.
    if expected != actual[len(INPUTS):]:
        raise SystemExit("Mismatch between reconstructed cells and manuscript table")
    print("SC Table 7: all three rows match the recorded trials.")


if __name__ == "__main__":
    main()
