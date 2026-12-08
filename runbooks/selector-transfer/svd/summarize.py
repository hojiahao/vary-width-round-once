"""Summarize the two SVD cases using only pre-specified complete paired rounds."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    cases = {}
    for case in ("well1033", "illc1033"):
        with (args.directory/f"{case}-timings.csv").open() as f:
            all_rows = list(csv.DictReader(f))
        assert len(all_rows) == 40
        rounds = {i: {} for i in range(1, 8)}
        comparisons = 0
        for row in all_rows:
            for key in ("product1", "product2", "product3", "lower", "upper"):
                assert int(row[key+"_mismatches"]) == 0
                comparisons += int(row[key+"_compared"])
            if int(row["round"]):
                rounds[int(row["round"])][row["method"]] = row
        methods = ["uniform","group8","group32","old_auto","new_auto"]
        assert all(set(r) == set(methods) for r in rounds.values())
        case_summary = {"outputs_compared_including_warmup": comparisons,
                        "audited_dots": {}, "methods": {}, "paired_savings_ms": {}}
        report = json.loads((args.directory/f"{case}-audit.json").read_text())
        case_summary["second_driver"] = report["second_driver"]
        for key in ("product1", "product2", "product3"):
            case_summary["audited_dots"][key] = len(report[key])
        for name in methods:
            rows = [r[name] for r in rounds.values()]
            stages = {s:median(float(x[s]) for x in rows) for s in
                      ("total_ms","products_ms","product1_ms","product2_ms","product3_ms","solve_ms","enclosure_ms")}
            plans = sorted({tuple(int(x[f"chosen{i}"]) for i in (1,2,3)) for x in rows})
            case_summary["methods"][name] = dict(stages, plans=plans, singular_radius=float(rows[0]["singular_radius"]))
        for baseline in methods[:4]:
            differences = [float(r[baseline]["total_ms"])-float(r["new_auto"]["total_ms"]) for r in rounds.values()]
            case_summary["paired_savings_ms"][f"new_vs_{baseline}"] = dict(
                median=median(differences), wins=sum(x>0 for x in differences),
                rounds=differences)
        cases[case] = case_summary
    (args.directory/"summary.json").write_text(json.dumps(cases, indent=2)+"\n")


if __name__ == "__main__":
    main()
