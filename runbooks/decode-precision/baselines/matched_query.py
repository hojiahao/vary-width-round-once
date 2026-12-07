"""Compare a fixed three-bit TurboQuant-MSE key to progressive keys at identical query precision."""
import csv
import sys
import math
from collections import defaultdict
from pathlib import Path
import numpy as np
from codec_replay import bfloat16, orthogonal_draw, sphere_codebook, attend, pack_rows, unpack_rows
from batch import write

root=Path(sys.argv[1])
plans={}
with (root/"policy/selected_actions.csv").open() as f:
    for r in csv.DictReader(f):
        if r["split"]=="test" and r["coarse"]=="midpoint" and r["budget"]=="key_or_query" and r["policy"]=="layer_static":
            plans[r["model"],r["prompt"],int(r["layer"]),int(r["position"]),int(r["kv_head"])]=r["action"]
rows=[]
for path in sorted((root/"captures").glob("*/test-*/layer-*.npz")):
    with np.load(path) as cap:
        q,k,v=(cap[name].astype(float) for name in ("q","k","v"))
        model,prompt,layer=(cap[name].item() for name in ("model","prompt","layer"))
        positions=cap["pos"]
    _,heads,d=q.shape
    groups=k.shape[1]
    width=heads//groups
    book=sphere_codebook(d,3)
    edges=(book[:-1].astype(float)+book[1:])/2
    for seed in (17,29,43):
        rot=orthogonal_draw(np.random.default_rng(seed),d)
        for group in range(groups):
            original=k[:,group]
            norms=np.linalg.norm(original,axis=1)
            units=np.divide(original,norms[:,None],out=np.zeros_like(original),where=norms[:,None]>0)
            packed=pack_rows(np.searchsorted(edges,units@rot),3)
            recon=(book[unpack_rows(packed,d,3)].astype(float)@rot.T)*norms.astype(np.float32)[:,None]
            for i,p in enumerate(positions):
                src=q[i,group*width:(group+1)*width]
                qr=bfloat16(src)
                hi=plans[model,prompt,layer,int(p),group]=="query"
                if not hi:
                    step=np.abs(qr).max(axis=1,keepdims=True)/7
                    mag=np.divide(np.abs(qr),step,out=np.zeros_like(qr),where=step>0)
                    qr=(np.sign(qr)*np.floor(mag+.5)*step).astype(np.float32).astype(float)
                keys=original[:p+1]
                vals=v[:p+1,group]
                current=(src@keys[-1])/math.sqrt(d)
                ref=attend(keys,src,vals,current)
                actual=attend(recon[:p+1],qr,vals,current)
                rows.append(dict(model=model,prompt=prompt,layer=layer,position=p,kv_head=group,seed=seed,
                                 query_bf16_heads=width if hi else 0,
                                 history_key_bytes=int(p)*(packed.shape[1]+4),shared_table_bytes=rot.nbytes+book.nbytes,
                                 sse=np.square(actual-ref).sum(),ref_sq=np.square(ref).sum()))
out=root/"baselines"
write(out/"matched_query_tq3_groups.csv",rows)
summary=[]
for model in sorted({r["model"] for r in rows}):
    for seed in (17,29,43):
        data=[r for r in rows if (r["model"],r["seed"])==(model,seed)]
        summary.append(dict(model=model,seed=seed,groups=len(data),history_key_bytes=sum(r['history_key_bytes'] for r in data),
                            query_bf16_heads=sum(r['query_bf16_heads'] for r in data),shared_table_bytes=data[0]['shared_table_bytes'],
                            relative_l2=math.sqrt(sum(r['sse'] for r in data)/sum(r['ref_sq'] for r in data))))
write(out/"matched_query_tq3_summary.csv",summary)
