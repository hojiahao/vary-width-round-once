"""Cross-fitted per-call controls and paired program savings for all five application families."""
import argparse
import csv
from collections import Counter
from dataclasses import dataclass
import hashlib
from math import isfinite
from pathlib import Path
from statistics import median

FIXED = ("uniform", "group32", "group8")
METHODS = (*FIXED, "old", "new")
ROUNDS = tuple(range(1,8))
CODES = {0:"uniform", 32:"group32", 8:"group8"}
ALIASES = {"auto-mixed":"old", "old_auto":"old", "auto-time":"new", "auto-timed":"new", "new_auto":"new"}
INPUTS = {"PPE354": "eigen", "PPE3594":"eigen", "BCSSTK14":"bcsstk14", "Water-DFMP2":"dfmp2",
          "well1033":"svd", "illc1033":"svd", "mcp100":"sdp", "mcp250-1":"sdp"}
EXTENSIONS = {"BCSSTK13":("bcsstk13","bcsstk14"), "Methane-DFMP2":("dfmp2-methane","dfmp2")}
COUNTS = {"eigen":2, "bcsstk14":1, "dfmp2":15, "svd":3, "sdp":2}


@dataclass
class Run:
    total: float
    calls: dict


def ms(row, field):
    value = float(row[field])
    if not isfinite(value) or value <= 0:
        raise ValueError(f"invalid {field} in {row}")
    return value


def read(path):
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            for key, val in row.items():
                if (key.endswith("_differences") or key == "differences") and int(val):
                    raise ValueError(f"numerical mismatch: {path} {key}")
            raw = row["method"]
            yield (int(row["round"]), ALIASES.get(raw, raw)), row


def extract(path, family):
    trials = {}
    cases = set()
    for key, row in read(path):
        if key in trials:
            raise ValueError(f"duplicate timing row in {path}: {key}")
        cases.add(row["case"])
        run = Run(ms(row,"total_ms"), {})
        if family in ("svd","eigen"):
            for idx in range(1,COUNTS[family]+1):
                run.calls[str(idx)] = ms(row,f"product{idx}_ms"), CODES[int(row[f"chosen{idx}"])]
        elif family == "sdp":
            for name in ("primal","dual"):
                run.calls[name] = ms(row,name+"_product_ms"), CODES[int(row["chosen_"+name])]
        elif family == "bcsstk14":
            run.calls["1"] = ms(row, "product_ms"), CODES[int(row["chosen"])]
        trials[key] = run
    if family == "dfmp2":
        for key, row in read(path.with_name("calls.csv")):
            calls = trials[key].calls
            call = str(int(row["call"]))
            if call in calls:
                raise ValueError(f"duplicate DF-MP2 call: {key}, {call}")
            calls[call] = ms(row,"product_ms"), CODES[int(row["chosen"])]
    if len(cases) != 1:
        raise ValueError(f"{path} must contain one case")
    if set(trials) != {(r,m) for r in (0,*ROUNDS) for m in METHODS}:
        raise ValueError(f"{path}: expected one warm-up and seven complete paired rounds for five policies")
    names = set(trials[(0,"uniform")].calls)
    if len(names) != COUNTS[family]:
        raise ValueError(f"{path}: invalid call count")
    for (rep, method), run in trials.items():
        if set(run.calls) != names:
            raise ValueError(f"{path}: missing call in {rep} {method}")
        if method in FIXED and any(chosen != method for _, chosen in run.calls.values()):
            raise ValueError(f"{path}: fixed method returned a different plan")
    return cases.pop(), trials


def csv_out(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def paired(case, family, trials):
    save, per_call, per_round, policies, by_call = [], [], [], [], []
    names = list(trials[(1,"uniform")].calls)
    label = dict(family=family,case=case)
    for method in METHODS:
        runs = [trials[(rep,method)] for rep in ROUNDS]
        elapsed = [r.total for r in runs]
        products = [sum(v[0] for v in r.calls.values()) for r in runs]
        plans = Counter(v[1] for r in runs for v in r.calls.values())
        policies.append(dict(**label,method=method,rounds=len(ROUNDS),calls_per_round=len(names),
                median_program_ms=median(elapsed),median_products_ms=median(products),
                median_share_products_pct=median(100*p/t for p,t in zip(products,elapsed)),
                selected_uniform=plans["uniform"],selected_group32=plans["group32"],selected_group8=plans["group8"]))
    for method in ("old","new"):
        for rep in ROUNDS:
            current = trials[rep,method]
            batch = []
            for name in names:
                # Tie order is uniform, coarse bins, then fine bins.
                ref = min(FIXED, key=lambda p: median(trials[r,p].calls[name][0] for r in ROUNDS if r != rep))
                actual, physical = current.calls[name]
                fixed = trials[rep,ref].calls[name][0]
                same = trials[rep,physical].calls[name][0]
                row = dict(**label,selector=method,round=rep,call=name,selected=physical,
                    fixed_from_other_six_rounds=ref,selected_matches_reference=int(physical==ref),
                    selector_ms=actual,reference_ms=fixed,same_fixed_ms=same,selector_minus_reference_ms=actual-fixed,
                    same_fixed_minus_reference_ms=same-fixed,selector_minus_same_fixed_ms=actual-same)
                batch.append(row)
            per_call.extend(batch)
            per_round.append(dict(**label,selector=method,round=rep,
                calls=len(batch),plan_matches=sum(r["selected_matches_reference"] for r in batch),
                selector_program_ms=current.total,
                **{f"{base}_minus_selector_program_ms":trials[rep,base].total-current.total
                   for base in (*FIXED,"old")},
                **{k:sum(r[k] for r in batch) for k in ("selector_ms","reference_ms","same_fixed_ms",
                    "selector_minus_reference_ms","same_fixed_minus_reference_ms","selector_minus_same_fixed_ms")}))
        for baseline in (*FIXED, *(["old"] if method=="new" else [])):
            seconds = [trials[r,baseline].total-trials[r,method].total for r in ROUNDS]
            products = [sum(trials[r,baseline].calls[n][0]-trials[r,method].calls[n][0] for n in names) for r in ROUNDS]
            pct = [100*d/trials[r,baseline].total for r,d in zip(ROUNDS,seconds)]
            save.append(dict(**label,selector=method,baseline=baseline,rounds=len(ROUNDS),
                program_saved_median_ms=median(seconds),program_saved_median_pct=median(pct),
                program_saved_min_ms=min(seconds),program_saved_max_ms=max(seconds),program_wins=sum(d>0 for d in seconds),
                products_saved_median_ms=median(products),product_sum_wins=sum(d>0 for d in products)))
        for name in names:
            rows = [r for r in per_call if r["selector"]==method and r["call"]==name]
            by_call.append(dict(**label,selector=method,call=name,
                selected=" ".join(sorted({r["selected"] for r in rows})),
                reference_modes=" ".join(sorted({r["fixed_from_other_six_rounds"] for r in rows})),
                plan_matches=sum(r["selected_matches_reference"] for r in rows),rounds=len(rows),
                median_selector_minus_reference_ms=median(r["selector_minus_reference_ms"] for r in rows)))
    return save, per_call, per_round, policies, by_call


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--extension", choices=sorted(EXTENSIONS), action="append",
                        help="analyze named supplemental input(s) in a separate output directory")
    args = parser.parse_args()
    inputs = {case:EXTENSIONS[case][1] for case in args.extension} if args.extension else INPUTS
    folders = {EXTENSIONS[case][0]: EXTENSIONS[case][1] for case in args.extension} if args.extension else {
        name:name for name in COUNTS}
    files = ("paired-program-savings.csv","per-call.csv","per-round-call-sums.csv",
             "policy-medians.csv","per-call-summary.csv")
    all_rows = {file:[] for file in files}
    cases, hashes = set(), {}
    for path in sorted(args.results.rglob("*timings.csv")):
        folder = path.relative_to(args.results).parts[0]
        if folder not in folders:
            continue
        family = folders[folder]
        case, trials = extract(path, family)
        if case in cases or inputs.get(case) != family:
            raise ValueError(f"duplicate or unexpected case in {path}: {case}")
        cases.add(case)
        sources = [path] if family!="dfmp2" else [path,path.with_name("calls.csv")]
        for source in sources:
            hashes[str(source.relative_to(args.results))] = hashlib.sha256(source.read_bytes()).hexdigest()
        for name, rows in zip(files, paired(case, family, trials)):
            all_rows[name].extend(rows)
    if cases != set(inputs):
        raise ValueError(f"missing inputs: {set(inputs)-cases}")
    args.out.mkdir(parents=True,exist_ok=True)
    for name, rows in all_rows.items():
        csv_out(args.out/name, rows)
    summary = []
    rounds = all_rows["per-round-call-sums.csv"]
    for case in sorted(cases):
        for selector in ("old","new"):
            rows = [r for r in rounds if r["case"]==case and r["selector"]==selector]
            summary.append(dict(case=case,family=inputs[case],selector=selector,
                matched=sum(r["plan_matches"] for r in rows),calls=sum(r["calls"] for r in rows),
                **{k:median(r[k] for r in rows) for k in ("selector_minus_reference_ms",
                    "same_fixed_minus_reference_ms","selector_minus_same_fixed_ms")}))
    csv_out(args.out/"per-input-call-regret.csv",summary)
    (args.out/"timing-sources.sha256").write_text("".join(f"{h}  {path}\n" for path,h in sorted(hashes.items())))


if __name__ == "__main__":
    main()
