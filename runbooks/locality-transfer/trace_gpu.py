"""Warm and capture host-to-host calls in isolated Nsight Systems ranges."""
import argparse
import ctypes as ct
from pathlib import Path

import numpy as np

from benchmark import Backends


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("library", type=Path)
    args = parser.parse_args()
    backend = Backends()
    runtime = ct.CDLL("libcudart.so.12")
    function = ct.CDLL(str(args.library.resolve())).run_certified
    original = backend.implementations["libcalibrated.so"]
    function.argtypes, function.restype = original.argtypes, original.restype
    backend.implementations["libcalibrated.so"] = function
    import torch
    products = []
    for scale in (100, 200):
        with np.load(f"exact/fiji_{scale}.npz") as matrices:
            a, bt, ref = (matrices[key] for key in ("a", "bt", "ref"))
        out = np.empty_like(ref)
        for method in ("uniform", "bins32", "calibrated"):
            for _ in range(2):
                backend.run(method, a, bt, out)
            if not np.array_equal(out.view(np.uint64), ref.view(np.uint64)):
                raise ArithmeticError("Unexpected output")
            products.append((scale, method, a, bt, out))
    if runtime.cudaProfilerStart():
        raise RuntimeError("Failed to start profiler")
    for rnd in range(5):
        for scale, method, a, bt, out in products:
            with torch.cuda.nvtx.range(f"{scale}/{method}/{rnd}"):
                backend.run(method, a, bt, out)
    if runtime.cudaProfilerStop():
        raise RuntimeError("Failed to stop profiler")


if __name__ == "__main__":
    main()
