"""Pair all non-warmup observations within a round, preserving execution positions."""
import argparse
import csv
from pathlib import Path
from statistics import median

methods = ["uniform", "group8", "group32", "auto-mixed"]
fixed = methods[:3]

def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))

def write(p, rows):
    with p.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)

def product(row):
    if "product_ms" in row:
        return float(row["product_ms"])
    return float(row["product1_ms"]) + float(row["product2_ms"])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    details, summaries = [], []
    case_paths = [root/"eigen"/f"{name}-timings.csv" for name in ("PPE354", "PPE3594")]
    case_paths.append(root/"bcsstk14"/"timings.csv")
    for path in case_paths:
        rows = [r for r in read(path) if int(r["round"]) > 0]
        case = rows[0]["case"]
        has_nearsum = any(row["method"] == "nearsum" for row in rows)
        measured_methods = [*methods, "nearsum"] if has_nearsum else methods
        by_method = {m: {} for m in measured_methods}
        for row in rows:
            samples = by_method[row["method"]]
            i = int(row["round"])
            if i in samples:
                raise ValueError(f"duplicate {case} {i}")
            samples[i] = row
        if any(set(samples) != set(range(1,8)) for samples in by_method.values()):
            raise ValueError("expected exactly seven complete rounds")
        for measure, value in (("total_ms",lambda r: float(r["total_ms"])), ("product_ms",product)):
            best = min(fixed, key=lambda m: median(value(r) for r in by_method[m].values()))
            control_methods = {"uniform", best}
            if has_nearsum:
                control_methods.add("nearsum")
            for m in measured_methods:
                for control in sorted(control_methods - {m}):
                    deltas, fractions, times, controls = [], [], [], []
                    for i in range(1,8):
                        cand = by_method[m][i]
                        reference = by_method[control][i]
                        t, c = value(cand), value(reference)
                        saving = c-t
                        percent = 100*saving/c
                        deltas.append(saving)
                        fractions.append(percent)
                        times.append(t)
                        controls.append(c)
                        details.append(dict(case=case,metric=measure,candidate=m,control=control,round=i,
                                            candidate_position=cand["position"],control_position=reference["position"],
                                            candidate_ms=t,control_ms=c,paired_saved_ms=saving,paired_saved_percent=percent))
                    summaries.append(dict(case=case,metric=measure,candidate=m,control=control,
                                          fastest_fixed_by_metric=best,rounds=len(times),candidate_median_ms=median(times),
                                          control_median_ms=median(controls),paired_median_saved_ms=median(deltas),
                                          paired_median_saved_percent=median(fractions),
                                          min_saved_ms=min(deltas),max_saved_ms=max(deltas),
                                          faster_rounds=sum(v>0 for v in deltas),tied_rounds=sum(v==0 for v in deltas),
                                          slower_rounds=sum(v<0 for v in deltas),
                                          round_order_signs="".join("+" if v>0 else "-" if v<0 else "0" for v in deltas)))
    write(root/"paired-raw.csv",details)
    write(root/"paired-summary.csv",summaries)

if __name__=="__main__":
    main()
