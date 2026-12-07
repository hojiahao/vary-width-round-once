"""Cross-check each C++ path using independent NumPy math on GQA/legacy fixtures."""
import argparse
import csv
from pathlib import Path

import numpy as np

from run import run


def bfloat(x):
    bits = x.view(np.uint32)
    return ((bits + 32767 + ((bits >> 16) & 1)) & np.uint32(0xffff0000)).view(np.float32)


def quant_rows(x):
    steps = np.max(np.abs(x), axis=-1, keepdims=True) / np.float32(7)
    scaled = np.divide(np.abs(x).astype(np.float64), steps, where=steps != 0,
                       out=np.zeros(x.shape, np.float64))
    mag = np.minimum(7, np.floor(scaled + .5)).astype(np.int32)
    return steps, mag


def direct3(k):
    base = np.abs(k).max(axis=1)
    best = np.full(k.shape[0], np.inf)
    decoded = np.zeros_like(k)
    for candidate in range(10, 21):
        scale = (base.astype(np.float64) * candidate / 112).astype(np.float32)[:, None]
        norm = np.divide(np.abs(k).astype(np.float64), 2 * scale, where=scale != 0,
                         out=np.zeros(k.shape, np.float64))
        level = 2 * np.minimum(3, np.floor(norm)) + 1
        # Match single-precision decoded products before independent FP64 scoring.
        signed = np.copysign(level.astype(np.float32) * scale, k)
        err = ((np.abs(k).astype(np.float64) - np.abs(signed))**2).sum(axis=1)
        change = err < best
        best[change] = err[change]
        decoded[change] = signed[change]
    return decoded


def independent(q, k, v, pos, head, coarse, route, window, score_scale):
    h = head // (q.shape[0] // k.shape[1])
    first = max(0, pos+1-window) if window else 0
    k, v, q = k[first:pos+1, h], v[first:pos+1, h], q[head]
    orig = k.astype(np.float64) @ q.astype(np.float64) * score_scale
    kn, qn = bfloat(k), bfloat(q)
    step, mag = quant_rows(k)
    fine = np.copysign(mag.astype(np.float32)*step, k)
    high = np.copysign(((mag // 2) * 2 + (.5 if coarse=="midpoint" else 0)).astype(np.float32) * step, k)
    qs, qm = quant_rows(qn)
    q4 = np.copysign(qm.astype(np.float32)*qs, qn)
    modes = {"base":(high,q4), "key":(fine,q4), "query":(high,qn), "both":(fine,qn),
             "int3_bf16":(direct3(k),qn), "int4_bf16":(fine,qn), "native_bf16":(kn,qn),
             "reference_fp32":(k,q)}
    kc, qc = modes[route]
    scores = kc.astype(np.float64) @ qc.astype(np.float64) * score_scale
    scores[-1] = orig[-1]
    def attention(x):
        raw = np.exp(x-x.max())
        return (raw/raw.sum()) @ v.astype(np.float64)
    y, yr = attention(scores), attention(orig)
    return [np.sum((y-yr)**2), yr @ yr, np.sum((scores-orig)**2)]


def check(source, output, binary):
    run(source, output, binary, {})
    with np.load(source) as f, output.open() as handle:
        positions = list(f["pos"])
        scale = float(f["score_scale"]) if "score_scale" in f else 1/np.sqrt(f["k"].shape[-1])
        window = int(f["window"]) if "window" in f else 0
        # Materialize once; compressed NPZ members decompress for each lookup.
        q, k, v = f["q"], f["k"], f["v"]
        checked = 0
        for row in csv.DictReader(handle):
            pos, head = int(row["position"]), int(row["head"])
            metrics = independent(q[positions.index(pos)], k, v, pos, head, row["coarse"], row["route"], window, scale)
            for name, expected in zip(("output_sse", "reference_norm_sq", "score_sse"), metrics):
                np.testing.assert_allclose(float(row[name]), expected, rtol=2e-6, atol=2e-12)
            hist = min(pos, window-1) if window else pos
            d, bits = k.shape[-1], int(row["k_bits"])
            read_bytes = (d*bits+7)//8
            if bits <= 4:
                read_bytes += 4
                if bits == 4 and row["coarse"] != "standalone":
                    read_bytes = 4 + (3*d+7)//8 + (d+7)//8
            assert int(row["history_k_read_bytes"]) == hist*read_bytes
            assert int(row["score_count"]) == hist+1
            checked += 1
    return checked


def main():
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("legacy", nargs="?", type=Path, help="optional directory of the four earlier stories260K captures")
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--real-captures", type=Path)
    args = p.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(313)
    q = rng.normal(size=(3,4,9)).astype(np.float32)
    k = rng.normal(size=(8,2,9)).astype(np.float32)
    v = rng.normal(size=k.shape).astype(np.float32)
    k[1,0] = 0
    k[2,0] = np.array([-7,-6,-3,-1,-0.,0.,1,6,7])
    q[1,0] = 0
    source = args.directory / "edge-gqa.npz"
    np.savez(source,q=q,k=k,v=v,pos=[0,3,7],window=4,model="fixture",prompt="edges",split="validation",layer=0)
    total = check(source, source.with_suffix(".csv"), args.binary)
    for num in range(4 if args.legacy is not None else 0):
        q, k, v = [], [], []
        for h in range(8):
            file = args.legacy / f"prompt-{num}-head-{h}" / "qkv.txt"
            with file.open() as f:
                fmt, t, d = f.readline().split()
                assert fmt == "QOZQKV1"
                t, d = int(t), int(d)
                x = np.fromiter(map(float, f.read().split()), dtype=np.float32)
            q.append(x[:d])
            key = x[d:(1+t)*d].reshape(t,d)
            val = x[(1+t)*d:].reshape(t,d)
            if h%2 == 0:
                k.append(key); v.append(val)
            else:
                np.testing.assert_array_equal(k[-1], key)
                np.testing.assert_array_equal(v[-1], val)
        source = args.directory / f"stories260K-doc{num}.npz"
        np.savez(source, q=np.asarray(q)[None], k=np.stack(k,1), v=np.stack(v,1), pos=[t-1],
                 model="stories260K", prompt=f"doc{num}", split="validation", layer=-1)
        total += check(source, source.with_suffix(".csv"), args.binary)
    if args.real_captures:
        for model, final in (("SmolLM2-135M", 29), ("Qwen2.5-0.5B", 23)):
            original = args.real_captures / model / "test-gzip" / f"layer-{final:02}.npz"
            target = args.directory / f"{model}-heldout-head-row.npz"
            with np.load(original) as archive:
                data = dict(archive)
            data["q"] = data["q"][-1:]
            data["pos"] = data["pos"][-1:]
            np.savez(target, **data)
            total += check(target, target.with_suffix(".csv"), args.binary)
    print(f"Passed independent NumPy checks on {total} route rows.")


if __name__ == "__main__":
    main()
