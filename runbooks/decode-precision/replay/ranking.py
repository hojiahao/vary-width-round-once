"""Quantify reversals in score vs output error and record which head changed rank."""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
import statistics


def save(path, rows):
    if not rows:
        raise ValueError("Expected at least one query")
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def sign(x): return (x > 0) - (x < 0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("shards", type=Path)
    p.add_argument("outdir", type=Path)
    args = p.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    identity = ("model", "prompt", "split", "layer", "position", "head", "kv_head", "coarse")
    detail = []
    for shard in sorted(args.shards.rglob("*.csv")):
        trials = defaultdict(dict)
        with shard.open() as handle:
            for r in csv.DictReader(handle):
                if r["coarse"] == "standalone":
                    continue
                obs = tuple(r[k] for k in identity)
                action = r["route"]
                if action in trials[obs]:
                    raise ValueError(f"Duplicate {obs} / {action}")
                trials[obs][action] = r
        for obs, arms in sorted(trials.items()):
            a, b = arms["key"], arms["query"]
            score = float(a["score_sse"])-float(b["score_sse"])
            output = float(a["output_sse"])-float(b["output_sse"])
            norm_sq = float(a["reference_norm_sq"])
            gap = ((math.sqrt(float(a["output_sse"])) - math.sqrt(float(b["output_sse"]))) / math.sqrt(norm_sq)
                   if norm_sq > 0 else float("nan"))
            reversed_preference = sign(score)*sign(output)<0
            detail.append({**dict(zip(identity, obs)), "key_minus_query_score_sse":score,
                           "key_minus_query_output_sse":output, "reference_norm_sq":float(a["reference_norm_sq"]),
                           "key_lower_score":int(score<0), "key_lower_output":int(output<0),
                           "ranking_tie":int(score==0 or output==0), "rank_reversed":int(reversed_preference),
                           "key_minus_query_rel_l2":gap,
                           "reversed_with_output_gap_ge_1pct":int(reversed_preference and abs(gap)>=0.01)})
    save(args.outdir/"per-head.csv", detail)
    for by in (("model","split","coarse"), ("model","prompt","split","coarse"),
               ("model","layer","split","coarse")):
        groups = defaultdict(list)
        for r in detail:
            groups[tuple(r[c] for c in by)].append(r)
        rows = []
        for ids, group in sorted(groups.items()):
            changed = sum(r["rank_reversed"] for r in group)
            proportions = []
            for doc in {r["prompt"] for r in group}:
                within = [r for r in group if r["prompt"]==doc]
                proportions.append(sum(r["rank_reversed"] for r in within)/len(within))
            rows.append({**dict(zip(by,ids)), "heads":len(group),
                         "documents":len(proportions), "key_lower_score":sum(r["key_lower_score"] for r in group),
                         "key_lower_output":sum(r["key_lower_output"] for r in group),
                         "ties":sum(r["ranking_tie"] for r in group), "reversals":changed,
                         "micro_reversal_rate":changed/len(group),
                         "reversed_with_output_gap_ge_1pct":sum(r["reversed_with_output_gap_ge_1pct"] for r in group),
                         "mean_within_document_reversal_rate":statistics.mean(proportions)})
        save(args.outdir/("by-"+"-".join(by)+".csv"), rows)


if __name__ == "__main__":
    main()
