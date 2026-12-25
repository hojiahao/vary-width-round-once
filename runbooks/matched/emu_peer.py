"""Interleave the timed Emu-II FP64 path, PyTorch DGEMM and resident SC27.

Use the pinned ExGEMM adapter's ref.cu for independent witness and full-array
checks. Both peer scores use the very same output that was timed.
"""
import argparse
import csv
import ctypes as C
import json
import math
from pathlib import Path
import random
import sys
import time

from selector_trial import SEED, check, digest, load, measure, prepare_one, timing, upload


PINNED = {
    "benchmarks/bench_utils.py": "08da4d25ba171d08e38be49a6b4010cb6d7f375104c96b0600931dc84cfc2f29",
    "csrc/apis/gemm.hpp": "0fce5310035d62159d003d6d50405c768d43fc908ef4eb5e405ef82d25563dbc",
    "emu_gemm/__init__.py": "26ee2acdb5d7ae1f7d0245819e749d47667d0f90f65418f5b1564ad2af615c98",
}


def fused_emu2(a, bt, out, channels):
    """Prepare constant parameters and scratch memory outside the timed call."""
    import bench_utils
    import emu_gemm
    import torch

    n = a.size(0)
    moduli = bench_utils.get_recommended_moduli(n, channels, target_bits=52)
    p, hi, lo, high, low, inverse = bench_utils.compute_crt_params(moduli)
    half = bench_utils.safe_P_half(math.log2(p), moduli, n)
    mods = torch.tensor(moduli, device="cuda", dtype=torch.int32)
    barrett = bench_utils._precompute_barrett_constants(moduli, "cuda")
    parts = [torch.tensor(v, device="cuda", dtype=torch.float64) for v in (hi, lo)]
    slices = torch.empty((2, channels, n, n), device="cuda", dtype=torch.int8)
    scales = torch.empty((2, 2, n), device="cuda", dtype=torch.float64)
    residues = torch.empty((channels, n, n), device="cuda", dtype=torch.uint8)

    def run():
        # The NT interface takes two row-major operands, A and B-transpose.
        for x, target, scale in zip((a, bt), slices, scales):
            emu_gemm.crt_dgemm_fused_scale_slice_nt(
                x, mods, *barrett, target, scale[0], scale[1], half, n, n)
        for i, modulus in enumerate(moduli):
            emu_gemm.int8_crt_dgemm_nt(slices[0, i], slices[1, i], residues[i], modulus)
        emu_gemm.crt_dgemm_crt_nt(residues, mods, *parts, high, low, inverse,
                                  scales[0, 1], scales[1, 1], out)

    return run


def run_peer(fn, out, lib, handle):
    import torch
    fn()
    out.fill_(math.nan)
    torch.cuda.synchronize()
    start = time.perf_counter_ns()
    fn()
    torch.cuda.synchronize()
    elapsed = time.perf_counter_ns() - start
    host = out.cpu()
    counts = (C.c_uint * 2)()
    check(lib.verify_ex(handle, host.data_ptr(), counts))
    return dict(ms=f"{elapsed / 1e6:.6f}", mismatches=counts[0], full_mismatches=counts[1])


def benchmark(case, path, channels, lib, rng, rounds, writer, stream):
    import torch
    n = int(case["n"])
    if not n or n % 128 or n != int(case["m"]) or n != int(case["k"]):
        raise ValueError("this adapter requires square orders divisible by 128")
    # The first two FP64 words contain four uint32 header fields. upload()
    # checks the complete binary layout and copies independent witnesses.
    handle = upload(case, path, lib)
    try:
        ref = measure(lib, handle, -1)
        if ref["mismatches"] or ref["full_mismatches"]:
            raise ArithmeticError("uniform reference failed")
        mapped = torch.from_file(str(path), size=2 + 2*n*n, dtype=torch.float64)
        a, bt = mapped[2:].reshape(2, n, n).cuda().unbind()
        out = torch.empty_like(a)
        peers = {"torch_dgemm": lambda: torch.mm(a, bt.T, out=out)}
        peers.update({f"emu_ii_{s}": fused_emu2(a, bt, out, s) for s in channels})
        for rep in range(rounds):
            methods = ["global", "auto_hist", *peers]
            rng.shuffle(methods)
            for position, method in enumerate(methods):
                if method in peers:
                    record = run_peer(peers[method], out, lib, handle)
                else:
                    record = timing(lib, handle, method)
                    if record["mismatches"] or record["full_mismatches"]:
                        raise ArithmeticError(f"SC27 comparison failed for {case['case']}")
                writer.writerow([case["case"], rep, position, method, record["ms"],
                                 case["references"], record["mismatches"], n*n, record["full_mismatches"]])
                stream.flush()
    finally:
        lib.matched_close(handle)


def main():
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--lib", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--generator", type=Path)
    parser.add_argument("--rounds", type=int, default=11)
    parser.add_argument("--channels", type=int, nargs="+", choices=range(8, 16), default=[8, 12, 15])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--emu-root", type=Path, help="installed A1 EmuGEMM source directory")
    source.add_argument("--native-only", action="store_true", help="adapter check, excludes EmuGEMM")
    args = parser.parse_args()
    if args.rounds < 1 or len(set(args.channels)) != len(args.channels):
        parser.error("need positive rounds and distinct channel counts")
    channels = [] if args.native_only else args.channels
    if channels:
        if torch.cuda.get_device_capability() not in [(9, 0), (10, 0)]:
            parser.error("the A1 artifact targets SM90 and SM100")
        for name, expected in PINNED.items():
            if digest(args.emu_root / name) != expected:
                parser.error(f"unexpected EmuGEMM A1 file: {name}")
        sys.path.insert(0, str(args.emu_root / "benchmarks"))
        import emu_gemm
        if digest(Path(emu_gemm.__file__)) != PINNED["emu_gemm/__init__.py"]:
            parser.error("the imported module differs from A1")
    with args.manifest.open() as stream:
        cases = list(csv.DictReader(stream))
    if not cases or len({r["case"] for r in cases}) != len(cases):
        parser.error("missing or duplicate cases")
    lib = load(args.lib)
    lib.verify_ex.argtypes = [C.c_void_p, C.c_void_p, C.POINTER(C.c_uint)]
    lib.verify_ex.restype = C.c_char_p
    lib.selector_run.argtypes = [C.c_void_p, C.c_int, C.POINTER(C.c_double), C.POINTER(C.c_int)]
    lib.selector_run.restype = C.c_char_p
    rng = random.Random(SEED)
    rng.shuffle(cases)
    args.output.mkdir(parents=True, exist_ok=False)
    info = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                cases=cases, rounds=args.rounds, channels=channels, seed=SEED, build=lib.config,
                script=digest(Path(__file__)), emu_files=PINNED if channels else {},
                metric="synchronized resident wall ms, warmup, reset and verification outside")
    (args.output / "provenance.json").write_text(json.dumps(info, indent=2))
    partial = args.output / "rounds.inprogress.csv"
    with partial.open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["case", "rep", "position", "method", "ms", "checked", "mismatches",
                         "full_checked", "full_mismatches"])
        for case in cases:
            path = prepare_one(case, args.inputs, args.generator)
            benchmark(case, path, channels, lib, rng, args.rounds, writer, stream)
    partial.rename(args.output / "rounds.csv")


if __name__ == "__main__":
    main()
