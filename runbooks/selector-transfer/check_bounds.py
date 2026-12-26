"""Compare frozen planner costs with the paired A100 run."""
import argparse
import csv
import math
from pathlib import Path


def read(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    cases = {row["case"]: row for row in rows}
    if len(cases) != 212 or len(cases) != len(rows):
        raise ValueError(f"expected 212 distinct cases in {path}")
    return cases


def report(predicted, measured):
    if predicted.keys() != measured.keys():
        raise ValueError("paired inputs differ")
    choices = {"0": "global", "8": "group8", "32": "group32", "1": "joint"}
    checked = []
    correct = ties = 0
    for name, row in predicted.items():
        actual = measured[name]
        if choices[row["plan"]] != actual["new_plan"]:
            raise ValueError(f"planner decision differs for {name}")
        lower, upper, online = (float(row[key]) for key in ("lower_ms", "upper_ms", "online_ms"))
        if not 0 < lower <= upper <= online < math.inf:
            raise ValueError(f"invalid cost interval for {name}")
        size = min(int(row["row_widths"]), int(row["col_widths"]))
        if size <= 17:
            if int(row["crosscheck_partitions"]) != 2 ** (size-1) or row["resolved"] != "1":
                raise ValueError(f"incomplete crosscheck for {name}")
            checked.append(row)
        difference = float(row["uniform_ms"]) - float(row["bin32_ms"])
        observed = float(actual["uniform"]) - float(actual["group32"])
        if difference == 0:
            ties += 1
        elif difference * observed > 0:
            correct += 1

    print("Matched recorded GPU plans", len(measured))
    print("Fixed-plan order predicted correctly", correct, "of", len(measured)-ties,
          "with", ties, "predicted ties")
    print("Crosscheck partitions", sum(int(r["crosscheck_partitions"]) for r in checked))
    for group, rows in [("Crosschecked", checked), ("All", list(predicted.values()))]:
        sums = [math.fsum(float(row[key]) for row in rows)
                for key in ("online_ms", "lower_ms", "upper_ms")]
        online, lower, upper = sums
        gap = [100 * (online/v - 1) for v in (upper, lower)]
        matches = sum(float(r["online_ms"]) - float(r["lower_ms"]) <=
                      1e-10 * max(1., float(r["online_ms"])) for r in rows)
        print(group, "matches to tolerance", matches, "of", len(rows))
        print("Estimated total ms, online and optimum bounds", *sums)
        print("Estimated excess (%) interval", *gap)
    print("Unresolved", [name for name, row in predicted.items() if row["resolved"] == "0"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bounds", type=Path)
    parser.add_argument("summary", type=Path)
    args = parser.parse_args()
    report(read(args.bounds), read(args.summary))
