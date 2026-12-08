"""Leave-one-round-out fixed-plan comparators on the archived NearSum run."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import median

FIXED = ("uniform", "group32", "group8")
CODE = {0: "uniform", 8: "group8", 32: "group32"}


def evaluate(path, calls):
    with path.open() as f:
        trials = {(int(row["round"]), row["method"]): row for row in csv.DictReader(f)
                  if int(row["round"]) > 0}
    rounds = sorted({rep for rep, _ in trials})
    if rounds != list(range(1, 8)):
        raise ValueError(f"{path}: expected seven rounds after warm-up")
    cases = {row["case"] for row in trials.values()}
    if len(cases) != 1:
        raise ValueError("need a single application per CSV")
    case = cases.pop()
    output = []
    for rep in rounds:
        others = [r for r in rounds if r != rep]
        for call, chosen_field in calls:
            fastest = min(FIXED, key=lambda op: median(float(trials[r, op][call]) for r in others))
            selected = CODE[int(trials[rep, "auto-mixed"][chosen_field])]
            selector = float(trials[rep,"auto-mixed"][call])
            selected_fixed = float(trials[rep,selected][call])
            best_fixed = float(trials[rep,fastest][call])
            output.append(dict(case=case, round=rep, call=call, fastest_from_other_rounds=fastest,
                  selected=selected, selected_matches_fastest=int(selected==fastest),
                  selector_ms=selector, physical_match_fixed_ms=selected_fixed,
                  fastest_fixed_ms=best_fixed, selector_minus_fastest_ms=selector-best_fixed,
                  matched_fixed_minus_fastest_ms=selected_fixed-best_fixed,
                  selector_minus_matched_fixed_ms=selector-selected_fixed))
    per_round = []
    for rep in rounds:
        rows = [r for r in output if r["round"] == rep]
        current = trials[rep,"auto-mixed"]
        sums = {key: sum(r[key] for r in rows) for key in (
            "selector_minus_fastest_ms", "matched_fixed_minus_fastest_ms", "selector_minus_matched_fixed_ms")}
        per_round.append(dict(case=case, round=rep, **sums,
            selector_minus_fixed32_end_to_end_ms=float(current["total_ms"])-float(trials[rep,"group32"]["total_ms"]),
            uniform_minus_selector_end_to_end_ms=float(trials[rep,"uniform"]["total_ms"])-float(current["total_ms"])))
    return output, per_round


def write(path, rows):
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    archive = Path(__file__).resolve().parents[1] / "eigenspectrum/results/nearsum-a100/run"
    calls, rounds, checks = [], [], {}
    for filename in ("eigen/PPE354-timings.csv", "eigen/PPE3594-timings.csv", "bcsstk14/timings.csv"):
        file = archive / filename
        fields = [("product1_ms","chosen1"), ("product2_ms","chosen2")] if "eigen" in filename else [("product_ms","chosen")]
        checks[filename] = hashlib.sha256(file.read_bytes()).hexdigest()
        app_calls, app_rounds = evaluate(file, fields)
        calls.extend(app_calls)
        rounds.extend(app_rounds)
    write(args.out/"per-call.csv", calls)
    write(args.out/"per-round.csv", rounds)
    summary = {}
    for name in sorted({r["case"] for r in rounds}):
        app = [r for r in rounds if r["case"] == name]
        summary[name] = {key: median(r[key] for r in app) for key in app[0] if key.endswith("_ms")}
        obs = [r for r in calls if r["case"] == name]
        summary[name]["physical_matches_out_of_call_observations"] = [
            sum(r["selected_matches_fastest"] for r in obs), len(obs)]
        summary[name]["cross_fitted_fixed_counts"] = Counter(r["fastest_from_other_rounds"] for r in obs)
    (args.out/"summary.json").write_text(json.dumps({"source_sha256": checks,"cases": summary},indent=2)+"\n")


if __name__ == "__main__":
    main()
