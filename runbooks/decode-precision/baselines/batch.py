"""Run and summarize codec references over immutable model/layer capture shards."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from codec_replay import run


def write(path, rows):
    tmp = path.with_suffix(".tmp")
    iterator = iter(rows)
    first = next(iterator)
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=first)
        w.writeheader()
        w.writerow(first)
        w.writerows(iterator)
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    captures, out = args.root/"captures", args.root/"baselines"
    inputs = sorted(captures.glob("*/*/layer-*.npz"))
    if not inputs:
        raise ValueError("no captures under root")
    for source in inputs:
        dest = (out / source.relative_to(captures)).with_suffix(".csv")
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists() or source.stat().st_mtime > dest.stat().st_mtime:
            write(dest, (row for seed in (17,29,43) for row in run(source,seed)))
    totals = defaultdict(lambda:[0,0.,0.,0,0,0])
    for f in out.glob("*/*/layer-*.csv"):
        for row in csv.DictReader(f.open()):
            key = (row["model"],row["prompt"].split("-")[0],row["method"],int(row["bits"]),int(row["seed"]))
            entry=totals[key]
            entry[0]+=1
            entry[1]+=float(row["output_sse"])
            entry[2]+=float(row["reference_norm_sq"])
            entry[3]+=int(row["history_key_bytes"])
            entry[4]=int(row["history_key_row_bytes"])
            entry[5]=int(row["shared_table_bytes"])
    summary=[]
    for key, (n,sse,norm,read,rowbytes,shared) in sorted(totals.items()):
        model,split,method,bits,seed=key
        summary.append(dict(model=model,split=split,method=method,bits=bits,seed=seed,
                            group_observations=n,history_key_bytes_per_token_group=rowbytes,
                            logical_history_read_sum=read,shared_rotation_table_bytes=shared,
                            output_sse=sse,reference_norm_sq=norm,relative_rmse=(sse/norm)**.5))
    write(out/"summary.csv",summary)
    print(f"{len(inputs)} capture shards, {len(summary)} pooled estimates",flush=True)


if __name__ == "__main__":
    main()
