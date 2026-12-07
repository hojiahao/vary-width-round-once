"""Summarize equal-budget oracle gaps, per-document signs, and the oracle action mixture."""
import argparse
import csv
import itertools
from collections import Counter, defaultdict
from pathlib import Path


def read(path):
    with path.open() as source:
        return list(csv.DictReader(source))


def write(path, rows):
    with path.open("w",newline="") as output:
        writer=csv.DictWriter(output,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results",type=Path)
    out=parser.parse_args().results
    cols=("model","split","coarse","budget")
    summaries=defaultdict(dict)
    for row in read(out/"summary.csv"):
        if row["budget"] in ("four_way","key_or_query"):
            summaries[tuple(row[k] for k in cols)][row["policy"]]=row
    documents=defaultdict(dict)
    for row in read(out/"per_document.csv"):
        documents[(tuple(row[k] for k in cols),row["policy"])][row["prompt"]]=float(row["output_sse"])
    result=[]
    for key, policies in summaries.items():
        reference=policies["layer_kv_static"]
        optimal=policies["oracle"]
        gap=float(reference["output_sse"])-float(optimal["output_sse"])
        for a,b in itertools.combinations(("random_expectation","layer_static","layer_kv_static","causal_ridge","oracle"),2):
            first,second=policies[a],policies[b]
            x,y=float(first["output_sse"]),float(second["output_sse"])
            left,right=documents[(key,a)],documents[(key,b)]
            assert left.keys()==right.keys()
            deltas=[left[p]-right[p] for p in sorted(left)]
            result.append(dict(zip(cols,key)) | dict(first=a,second=b,documents=len(deltas),
                second_lower_error_documents=sum(d>0 for d in deltas),tied_documents=sum(d==0 for d in deltas),
                relative_l2_first=first["relative_l2"],relative_l2_second=second["relative_l2"],
                second_sse_reduction_fraction=(x-y)/x if x else "",
                second_rel_l2_reduction_fraction=1-float(second["relative_l2"])/float(first["relative_l2"]) if x else "",
                second_fraction_oracle_gap_vs_layer_kv=(float(reference["output_sse"])-y)/gap if gap else ""))
    write(out/"matched_gaps.csv",result)
    counts=defaultdict(Counter)
    for row in read(out/"selected_actions.csv"):
        if row["policy"]=="oracle" and row["budget"]=="unconstrained":
            for layer in ("all",row["layer"]):
                counts[row["model"],row["split"],row["coarse"],layer][row["action"]]+=1
    composition=[]
    for key, counter in sorted(counts.items()):
        composition.append(dict(zip(("model","split","coarse","layer"),key)) |
            dict(total_groups=sum(counter.values()),**{k:counter[k] for k in ("base","key","query","both")}))
    write(out/"unrestricted_oracle_counts.csv",composition)


if __name__=="__main__":
    main()
