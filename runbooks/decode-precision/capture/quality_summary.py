"""Aggregate whole-model token NLL and report paired prompt-level results."""
import argparse
import csv
import json
import math
from pathlib import Path


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(root):
    records=[]
    for sub in [root/"SmolLM2-135M",root/"Qwen2.5-0.5B",root/"qwen-target-calibrated"/"Qwen2.5-0.5B"]:
        for path in sorted(sub.glob("*.json")):
            r=json.loads(path.read_text())
            fit="Qwen" if "qwen-target-calibrated" in path.parts else "Smol"
            if r["mode"] in {"fp32","direct3_bf16","direct4_bf16","channel4_bf16"}:
                fit="none"
            records.append(dict(**r,fit=fit))
    assert records
    docrows=[]; totals={}; choice=[]
    for r in records:
        key=r["model"],r["fit"],r["mode"]
        row=dict(model=key[0],calibration=key[1],mode=key[2],prompt=r["example"])
        if r["task"]=="nll":
            n,loss=r["count"],r["total_nll"]
            assert len(r["token_nll"])==n and abs(sum(r["token_nll"])-loss)<1e-7
            docrows.append(dict(**row,count=n,total_nll=loss,perplexity=math.exp(loss/n)))
            totals.setdefault(key,[]).append((n,loss))
        else:
            choice.append(dict(**row,tokens=len(r["input_ids"]),correct=r["correct"],
                               red_minus_blue_logit=r["red_logit"]-r["blue_logit"]))
    summary=[]
    for (model,fit,mode),vals in sorted(totals.items()):
        n=sum(v[0] for v in vals)
        loss=sum(v[1] for v in vals)
        summary.append(dict(model=model,calibration=fit,mode=mode,prompts=len(vals),predictions=n,
                            total_nll=loss,mean_nll=loss/n,perplexity=math.exp(loss/n)))
    write_csv(root/"perplexity-summary.csv",summary)
    write_csv(root/"per-document.csv",docrows)
    if choice:
        write_csv(root/"retrieval.csv",choice)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    summarize(p.parse_args().root)
