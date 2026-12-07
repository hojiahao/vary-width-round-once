"""Replay published key estimators on a group of heads sharing identical physical keys."""
import argparse
import csv
import math
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "quantizer-reference"))
from replay import orthogonal_draw, pack_rows, rabitq, sphere_codebook, turboquant, unpack_rows


def bfloat16(values):
    bits = values.astype(np.float32).view(np.uint32)
    rounded = (bits + np.uint32(0x7fff) + ((bits >> 16) & 1)) & np.uint32(0xffff0000)
    return rounded.view(np.float32).astype(np.float64)


def keys_for_methods(k, rotation, projection):
    """Materializing the score-equivalent reconstruction is solely for quality evaluation."""
    n, d = k.shape
    norms = np.linalg.norm(k, axis=1)
    units = np.divide(k, norms[:, None], out=np.zeros_like(k), where=norms[:, None] > 0)
    probe = np.linspace(-1, 1, d)
    for name, bits in (("rabitq", 1), ("tq_mse", 2), ("tq_prod", 2),
                       ("tq_mse", 3), ("tq_prod", 3), ("tq_mse", 4), ("tq_prod", 4)):
        if name == "tq_mse":
            codebook = sphere_codebook(d, bits)
            edges = (codebook[:-1].astype(float) + codebook[1:]) / 2
            packed = pack_rows(np.searchsorted(edges, units @ rotation), bits)
            meta = norms.astype(np.float32)
            centers = codebook[unpack_rows(packed, d, bits)].astype(float)
            reconstructed = (centers @ rotation.T) * meta[:, None]
            size = packed.nbytes + meta.nbytes
            shared = codebook.nbytes + rotation.nbytes
        else:
            result = (rabitq(probe, units, norms, rotation) if name == "rabitq" else
                      turboquant(probe, units, norms, rotation, projection, bits))
            scores, reconstructed, codes, meta, shared = result
            np.testing.assert_allclose(reconstructed @ probe, scores, rtol=1e-7, atol=2e-8)
            size = codes + meta
        assert size % n == 0
        yield name, bits, reconstructed, size // n, shared


def attend(k, q, v, current):
    scores = (k @ q.T) / math.sqrt(k.shape[1])
    scores[-1] = current
    weights = np.exp(scores - scores.max(axis=0))
    weights /= weights.sum(axis=0)
    return weights.T @ v


def run(path, seed):
    with np.load(path, allow_pickle=False) as cap:
        q, k, v = (cap[x].astype(float) for x in ("q", "k", "v"))
        pos = cap["pos"].astype(int)
        model = str(cap["model"].item()) if "model" in cap else path.parents[1].name
        prompt = str(cap["prompt"].item()) if "prompt" in cap else path.parent.name
        layer = int(cap["layer"].item()) if "layer" in cap else path.stem
    p_count, h_count, dim = q.shape
    groups = k.shape[1]
    assert k.shape == v.shape and h_count % groups == 0 and len(pos) == p_count
    size = h_count // groups
    rng = np.random.default_rng(seed)
    rotation = orthogonal_draw(rng, dim)
    projection = rng.standard_normal((dim, dim)).astype(np.float32)
    for g in range(groups):
        sl = slice(g*size, (g+1)*size)
        for method, bits, reconstructed, row_bytes, shared in keys_for_methods(k[:,g,:], rotation, projection):
            for i, p in enumerate(pos):
                if p < 0 or p >= len(k):
                    raise ValueError("position is out of range")
                qp = q[i,sl]
                keys, vals = k[:p+1,g,:], v[:p+1,g,:]
                current = (qp @ keys[-1]) / math.sqrt(dim)
                ref = attend(keys, qp, vals, current)
                out = attend(reconstructed[:p+1], bfloat16(qp), vals, current)
                yield dict(model=model,prompt=prompt,layer=layer,position=p,kv_head=g,
                           query_heads=size,seed=seed,method=method,bits=bits,
                           history_key_bytes=int(p)*row_bytes,history_key_row_bytes=row_bytes,
                           shared_table_bytes=shared,current_key_bytes=dim*4,
                           value_bytes=(int(p)+1)*dim*4,
                           output_sse=np.square(out-ref).sum(),reference_norm_sq=np.square(ref).sum())


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("capture",type=Path)
    ap.add_argument("output",type=Path)
    ap.add_argument("--seeds",nargs="+",type=int,default=[17,29,43])
    args=ap.parse_args()
    temp=args.output.with_suffix(".tmp")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with temp.open("w",newline="") as f:
        writer=None
        for seed in args.seeds:
            for row in run(args.capture,seed):
                if writer is None:
                    writer=csv.DictWriter(f,fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
    if writer is None:
        raise ValueError("no query groups evaluated")
    temp.replace(args.output)


if __name__ == "__main__":
    main()
