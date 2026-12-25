"""Run the original seven arms and pooled flag arm in every shuffled block."""
import argparse
import csv
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STAGE = ROOT/"gate2"
sys.path.insert(0, str(STAGE))
import hybrid

original_audit = hybrid.audit
hybrid.METHODS += ("block",)


def compare(rows, m, n, k, reason):
    original_audit({a: r for a, r in rows.items() if a != "block"}, m, n, k, reason)
    for key in ("identity_check", "selected", "replayed"):
        if rows["hybrid"][key] != rows["block"][key]:
            raise ArithmeticError(f"block aggregation changed {key} at {m}x{n}x{k}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    hybrid.audit = compare
    sys.argv += ["--rounds", "11", "--lib", str(STAGE/"gate.so")]
    hybrid.main()
    with (args.output/"case-medians.csv").open() as f:
        rows = list(csv.DictReader(f))
    summary = {}
    for label, flag in (("all", None), ("matched", "1"), ("rejected", "2"), ("bypass", "0")):
        group = [r for r in rows if flag is None or r["identity_check"] == flag]
        if not group:
            continue
        totals = {a: sum(float(r[a+"_ms"]) for r in group) for a in hybrid.METHODS}
        summary[label] = dict(cases=len(group), total_ms=totals,
                              wins_over_v1=sum(float(r["block_ms"]) < float(r["hybrid_ms"]) for r in group))
        print(label, summary[label], flush=True)
    summary["driver_sha256"] = hybrid.digest(Path(__file__))
    (args.output/"gate-summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
