"""Recompute the eight-arm comparison and reject changed inputs or branches."""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"hybrid_trial"))
import score


def verify(run, manifest):
    # Use the seven-arm audit for all original policies and demand identical
    # selection and repair decisions for the additional arm on each call.
    original = score.audit

    def check_arm(rows, m, n, k, reason):
        original({a: r for a, r in rows.items() if a != "block"}, m, n, k, reason)
        for key in ("identity_check", "selected", "replayed"):
            if rows["hybrid"][key] != rows["block"][key]:
                raise ValueError(f"gate changed {key} on {m}x{n}x{k}")

    old_methods = score.METHODS
    score.audit = check_arm
    score.METHODS = old_methods + ("block",)
    try:
        cases = score.check_rows(run, manifest)
    finally:
        score.audit = original
        score.METHODS = old_methods
    summary = json.loads((run/"gate-summary.json").read_text())
    for label, flag in (("all", None), ("matched", "1"), ("rejected", "2"), ("bypass", "0")):
        group = [r for r in cases if flag is None or r["identity_check"] == flag]
        if not group:
            continue
        totals = {a: sum(float(r[a+"_ms"]) for r in group) for a in old_methods+("block",)}
        wins = sum(r["block_ms"] < r["hybrid_ms"] for r in group)
        if summary[label] != dict(cases=len(group), total_ms=totals, wins_over_v1=wins):
            raise ValueError(f"group totals changed for {label}")
        print(label, len(group), "wins vs v1", wins, "layout", round(totals["layout"], 6),
              "shape", round(totals["shape"], 6), "v1", round(totals["hybrid"], 6),
              "v2", round(totals["block"], 6), "layout/v2", round(totals["layout"]/totals["block"], 4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    verify(args.run, args.manifest)
