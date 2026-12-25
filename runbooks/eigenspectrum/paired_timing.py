"""Compare two methods in one application's matched, verified timing CSV."""
import argparse
import csv
from math import isfinite
from pathlib import Path
from statistics import median
import sys


def timings(path, baseline, candidate, product_fields):
    if baseline == candidate or len(set(product_fields)) != len(product_fields):
        raise ValueError("Choose distinct methods and distinct non-overlapping product columns")
    cases = set()
    pairs = {}
    for row in csv.DictReader(path.open(newline="")):
        cases.add(row["case"])
        j = int(row["round"])
        if j < 0:
            raise ValueError("Round numbers must be nonnegative")
        method = row["method"]
        if j == 0 or method not in (baseline, candidate):
            continue
        checks = [v for k,v in row.items() if k.endswith("_differences")]
        if not checks or any(int(v) for v in checks):
            raise ValueError(f"Absent numerical audit or nonzero differences at round {j}, {method}")
        group = pairs.setdefault(j, {})
        if method in group:
            raise ValueError(f"Repeated row for {j}, {method}")
        total = float(row["total_ms"])
        values = [float(row[f]) for f in product_fields]
        if not all(isfinite(v) and v > 0 for v in [total,*values]) or sum(values) > total:
            raise ValueError(f"Invalid durations for {j}, {method}")
        group[method] = total, sum(values)
    if len(cases) != 1 or not pairs:
        raise ValueError("Provide one application's timed, paired rounds")
    result = []
    for j, group in sorted(pairs.items()):
        if set(group) != {baseline,candidate}:
            raise ValueError(f"Unpaired round {j}")
        b,p = group[baseline]
        a,q = group[candidate]
        result.append(dict(
            case=next(iter(cases)), baseline=baseline, candidate=candidate, round=j,
            base_app_ms=b, new_app_ms=a, base_products_ms=p, new_products_ms=q,
            base_product_share_pct=100*p/b, product_speedup=p/q, app_speedup=b/a,
            product_saved_ms=p-q, app_saved_ms=b-a, app_saved_pct=100*(b-a)/b))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    parser.add_argument("--products", required=True, nargs="+",
                        help="Non-overlapping elapsed product columns in ms included in total_ms")
    args = parser.parse_args()
    if 'total_ms' in args.products:
        parser.error('Product elapsed columns must exclude total_ms')
    try:
        rows = timings(args.file,args.baseline,args.candidate,args.products)
    except (KeyError, ValueError) as e:
        parser.error(str(e))
    writer = csv.DictWriter(sys.stdout,fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
    med = dict(rows[0],round='paired_median')
    for key in list(med)[4:]:
        med[key] = median(r[key] for r in rows)
    writer.writerow(med)


if __name__ == "__main__":
    main()
