"""Replay a capture NPZ through the C++17 evaluator and atomically publish its CSV."""
import argparse
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import numpy as np


def write_capture(source, destination):
    with np.load(source, allow_pickle=False) as data:
        q, k, v = (np.asarray(data[name], dtype="<f4", order="C") for name in ("q", "k", "v"))
        pos = data["pos"] if "pos" in data else data["positions"]
        if q.ndim != 3 or k.ndim != 3 or v.shape != k.shape:
            raise ValueError("Expected Q[P,H,D] with K and V both [T,Hkv,D]")
        if pos.ndim != 1 or not np.issubdtype(pos.dtype, np.integer):
            raise ValueError("Positions must be integers in an array of shape [P]")
        npos, nquery, dim = q.shape
        nt, nkv, kdim = k.shape
        if not all((npos, nquery, dim, nt, nkv)) or nquery % nkv or kdim != dim:
            raise ValueError("Invalid GQA shape")
        if pos.size != npos or pos.min() < 0 or pos.max() >= nt:
            raise ValueError("Causal query positions outside captured K/V")
        if not all(np.isfinite(x).all() for x in (q, k, v)):
            raise ValueError("Expected finite Q/K/V values")
        scale = float(data["score_scale"]) if "score_scale" in data else 1 / np.sqrt(dim)
        window = int(data["window"]) if "window" in data else 0
        if not np.isfinite(scale) or scale <= 0 or window < 0:
            raise ValueError("Unsupported score scale or causal window")
        destination.write(struct.pack("<6Id", npos, nquery, nt, nkv, dim, window, scale))
        for arr in (pos.astype("<u4"), q, k, v):
            destination.write(memoryview(arr).cast("B"))
        return {key: str(data[key].item()) for key in ("model", "prompt", "split", "layer") if key in data}


def run(source, target, binary, overrides):
    if sys.byteorder != "little":
        raise RuntimeError("Replay binary requires a little-endian host")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile() as capture, tempfile.NamedTemporaryFile(
            mode="wb", dir=target.parent, delete=False, suffix=".partial") as out:
        try:
            labels = write_capture(source, capture)
            labels.update({key: str(value) for key, value in overrides.items() if value is not None})
            capture.flush()
            args = [str(binary.resolve()), capture.name] + [labels[key] for key in ("model", "prompt", "split", "layer")]
            subprocess.run(args, stdout=out, check=True)
            out.flush()
            os.replace(out.name, target)
        finally:
            Path(out.name).unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("csv", type=Path)
    p.add_argument("--binary", type=Path, required=True)
    for name in ("model", "prompt", "split", "layer"):
        p.add_argument("--" + name)
    args = p.parse_args()
    run(args.capture, args.csv, args.binary, {key: getattr(args, key) for key in ("model", "prompt", "split", "layer")})


if __name__ == "__main__":
    main()
