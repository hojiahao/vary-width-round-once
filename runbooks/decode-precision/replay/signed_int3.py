"""Supplemental eight-code, zero-preserving INT3 keys with unmodified BF16 queries."""
import argparse
import csv
from pathlib import Path

import numpy as np


def signed_keys(k):
    # One FP32 step per historical key. The eight representable integers are -4,...,3.
    base = np.maximum(np.max(k, axis=-1)/3, -np.min(k, axis=-1)/4).astype(np.float32)[..., None]
    best_sse = np.full(k.shape[:2], np.inf)
    decoded = np.zeros_like(k)
    for factor in np.arange(10, 21)/16:
        step = (base * factor).astype(np.float32)
        ratio = np.divide(k, step, where=step != 0, out=np.zeros_like(k))
        code = np.clip(np.rint(ratio), -4, 3)
        restored = code*step
        sse = np.sum((restored.astype(np.float64)-k)**2, axis=-1)
        improve = sse < best_sse
        best_sse[improve] = sse[improve]
        decoded[improve] = restored[improve]
    return decoded.astype(np.float64)


def replay(path):
    with np.load(path) as f:
        k, v, q, pp = (f[s] for s in ("k", "v", "q", "pos"))
        model, doc, split, layer = (f[s].item() for s in ("model", "prompt", "split", "layer"))
        scale = float(f["score_scale"]) if "score_scale" in f else 1/np.sqrt(k.shape[-1])
        window = int(f["window"]) if "window" in f else 0
    encoded, k, v = signed_keys(k), k.astype(np.float64), v.astype(np.float64)
    h, d = q.shape[1:]
    by_head = h // k.shape[1]
    bits = q.view(np.uint32)
    qbf = ((bits + 32767 + ((bits >> 16) & 1)) & np.uint32(0xffff0000)).view(np.float32)
    for p, pos in enumerate(pp):
        first = max(0, pos+1-window) if window else 0
        for head in range(h):
            kh = head // by_head
            original = k[first:pos+1,kh] @ q[p,head] * scale
            approx = encoded[first:pos+1,kh] @ qbf[p,head] * scale
            approx[-1] = original[-1]
            def out(logits):
                weights = np.exp(logits-logits.max())
                return weights @ v[first:pos+1,kh] / weights.sum()
            ref = out(original)
            err = out(approx)-ref
            yield [model,doc,split,layer,pos,head,kh,d,(pos-first)*(4+(3*d+7)//8),err@err,ref@ref,np.sum((approx-original)**2)]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("captures",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    with args.output.open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow("model,prompt,split,layer,position,head,kv_head,head_dim,history_k_read_bytes,output_sse,reference_norm_sq,score_sse".split(","))
        for cap in sorted(args.captures.rglob("*.npz")):
            writer.writerows(replay(cap))


if __name__=="__main__":
    main()
