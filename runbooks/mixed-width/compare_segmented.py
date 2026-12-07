"""Paired wall-clock GEMM timing with full-word checks on archived operands."""
import argparse
import csv
import ctypes as ct
import hashlib
import json
import random
import struct
import time
from pathlib import Path

import numpy as np


def file_digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lib", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("inputs", nargs="+", type=Path)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("rounds must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    dp = ct.POINTER(ct.c_double)
    call = ct.CDLL(str(args.lib.resolve())).run_certified
    call.argtypes = [dp, dp, ct.c_int, ct.c_int, ct.c_int, ct.c_int, dp, ct.POINTER(ct.c_uint64)]
    call.restype = ct.c_char_p
    keys = ["case", "round", "position", "method", "m", "n", "k", "total_ms", "bin",
            "compared_words", "different_words", "output_sha256"]
    seed = 761239
    methods = {"auto-mixed": -2, "one-segment": -4, "sixteen-segments": -3}
    manifest = {"library_sha256": file_digest(args.lib), "seed": seed, "policy_codes": methods,
                "warmup_round": 0, "input_sha256": {p.name: file_digest(p) for p in args.inputs}}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with (args.output / "timings.csv").open("w", newline="") as log:
        writer = csv.DictWriter(log, fieldnames=keys)
        writer.writeheader()
        for index, path in enumerate(args.inputs):
            with path.open("rb") as data:
                m, n, k, _ = struct.unpack("<IIII", data.read(16))
                left = np.fromfile(data, "<f8", m*k)
                right_t = np.fromfile(data, "<f8", n*k)
            if left.size != m*k or right_t.size != n*k:
                raise ValueError(f"short operands in {path}")
            rng = random.Random(seed + index)
            result = np.empty(m*n, dtype=np.float64)
            stat = (ct.c_uint64 * 4)()
            left_ptr, right_ptr, out_ptr = [a.ctypes.data_as(dp) for a in (left, right_t, result)]
            err = call(left_ptr, right_ptr, m, n, k, 0, out_ptr, stat)
            if err:
                raise RuntimeError(err.decode())
            reference = result.view(np.uint64).copy()
            reference_sha = hashlib.sha256(reference).hexdigest()
            for rep in range(args.rounds + 1):
                order = list(methods)
                if rep:
                    rng.shuffle(order)
                for pos, name in enumerate(order):
                    start = time.perf_counter_ns()
                    err = call(left_ptr, right_ptr, m, n, k, methods[name], out_ptr, stat)
                    elapsed = (time.perf_counter_ns() - start) / 1e6
                    if err:
                        raise RuntimeError(err.decode())
                    diff = int(np.count_nonzero(reference != result.view(np.uint64)))
                    writer.writerow(dict(zip(keys, (path.stem, rep, pos, name, m, n, k, elapsed,
                                                     stat[0], reference.size, diff,
                                                     hashlib.sha256(result).hexdigest() if diff else reference_sha))))
                    log.flush()
                    if diff:
                        raise RuntimeError(f"{path.name} {name}: {diff} different output words")
            print(path.stem, m, n, k, "complete", flush=True)


if __name__ == "__main__":
    main()
