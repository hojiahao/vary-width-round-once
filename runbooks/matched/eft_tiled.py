"""Paired short-dot study. Include resident computation and exact repairs in wall time."""
import argparse
import csv
import ctypes as C
from fractions import Fraction
import json
import math
from pathlib import Path
import random
from statistics import median
import struct
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from paired import SEED, check, load, measure
from run_matched import digest, prepare_one, write_csv
from selector_trial import upload


METHODS = ("global", "group32", "tiled")
FIELDS = ("case", "m", "n", "k", "rep", "position", "method", "ms", "checked", "full_checked",
          "mismatches", "full_mismatches", "replayed")


def tiled(dll, ptr):
    ms = C.c_double()
    stats = (C.c_uint * 3)()
    check(dll.tiled_run(ptr, C.byref(ms), stats))
    if not math.isfinite(ms.value) or ms.value <= 0:
        raise ArithmeticError("invalid tiled elapsed time")
    return dict(ms=f"{ms.value:.6f}", mismatches=stats[0], full_mismatches=stats[1], replayed=stats[2])


def edges(path):
    # Partial tiles and K tails. Include exact cancellation of two overflowing
    # products, zeros of both signs, a rounding tie and tiny product residuals.
    tiny = 2.**-1074
    rows = [(0., 0., 0., 0., 0.), (2.**1023, 2.**1023, 1., 0., 0.),
            (1., 0., 2.**-52, 0., 0.), (0., 0., 0., -tiny, 0.),
            (0., 0., 0., tiny, tiny), (1., 1., -1., 0., 0.)]
    cols = [(2., -2., 1., .5, .5), (-2., 2., 1., .25, .5),
            (1., -1., 1., 1., 1.), (.5, -.5, -2., .5, 1.)]
    a, bt = (rows*3)[:17], (cols*5)[:19]
    spec = dict(m=len(a), n=len(bt), k=5, references=len(a)*len(bt), case="eft-edge")
    zeros = 0
    with path.open("xb") as f:
        f.write(struct.pack("<4I", len(a), len(bt), 5, spec["references"]))
        for row in a + bt:
            f.write(struct.pack("<5d", *row))
        for i, left in enumerate(a):
            for j, right in enumerate(bt):
                total = sum(Fraction(x)*Fraction(y) for x, y in zip(left, right))
                rounded = float(total)
                zeros += rounded == 0.
                f.write(struct.pack("<Qd", i*len(bt)+j, rounded))
    return spec, zeros


def benchmark(case, path, dll, rounds, rng, stream, writer):
    m, n, k = (int(case[t]) for t in ("m", "n", "k"))
    ptr = upload(case, path, dll)
    timings = {method: [] for method in METHODS}
    counts = set()
    try:
        reference = measure(dll, ptr, -1)
        if reference["mismatches"] or reference["full_mismatches"]:
            raise ArithmeticError(f"invalid uniform reference for {case['case']}")
        for rep in range(rounds):
            order = list(METHODS)
            rng.shuffle(order)
            for position, method in enumerate(order):
                if method == "tiled":
                    data = tiled(dll, ptr)
                    counts.add(data["replayed"])
                else:
                    data = measure(dll, ptr, 7 if method == "group32" else 0)
                    if data["selected"] != method:
                        raise RuntimeError("fixed arm changed")
                row = dict(case=case["case"], m=m, n=n, k=k, rep=rep, position=position,
                           method=method, checked=case["references"], full_checked=m*n,
                           replayed=data.get("replayed", ""), ms=data["ms"],
                           mismatches=data["mismatches"], full_mismatches=data["full_mismatches"])
                writer.writerow(row)
                stream.flush()
                if row["mismatches"] or row["full_mismatches"]:
                    raise ArithmeticError(row)
                timings[method].append(float(data["ms"]))
    finally:
        dll.matched_close(ptr)
    if len(counts) != 1 or max(counts) > m*n:
        raise ArithmeticError(f"unstable replay counts {counts}")
    return dict(case, replayed=counts.pop(), outputs=m*n,
                **{name+"_ms": median(values) for name, values in timings.items()})


def summarize(rows):
    totals = {m: sum(row[m+"_ms"] for row in rows) for m in METHODS}
    return dict(cases=len(rows), outputs=sum(r["outputs"] for r in rows),
                replayed=sum(r["replayed"] for r in rows), total_ms=totals,
                vs_group32=totals["group32"]/totals["tiled"],
                wins=sum(r["tiled_ms"] < min(r["group32_ms"], r["global_ms"]) for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "inputs", "lib", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--max-k", type=int, default=512)
    args = parser.parse_args()
    with args.manifest.open(newline="") as stream:
        cases = [c for c in csv.DictReader(stream) if int(c["k"]) <= args.max_k]
    if not cases or len({c["case"] for c in cases}) != len(cases) or args.rounds < 1:
        parser.error("expected unique inputs and positive rounds")
    dll = load(args.lib)
    dll.tiled_run.argtypes = [C.c_void_p, C.POINTER(C.c_double), C.POINTER(C.c_uint)]
    dll.tiled_run.restype = C.c_char_p
    rng = random.Random(SEED)
    rng.shuffle(cases)
    args.output.mkdir(exist_ok=False, parents=True)
    info = dict(cases=cases, seed=SEED, methods=METHODS, rounds=args.rounds, max_k=args.max_k,
                build=dll.config, manifest_sha256=digest(args.manifest),
                script=digest(Path(__file__)), kernel=digest(HERE/"eft_tiled.cu"))
    (args.output/"provenance.json").write_text(json.dumps(info, indent=2))
    edgefile = args.output/"edge.bin"
    spec, zeros = edges(edgefile)
    with (args.output/"edges.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        edge = benchmark(spec, edgefile, dll, 1, random.Random(SEED), stream, writer)
        if not zeros <= edge["replayed"] < edge["outputs"]:
            raise ArithmeticError(f"exercise both certificate paths: {edge}")
        print("edge", edge, flush=True)
    rows = []
    temp = args.output/"rounds.inprogress.csv"
    with temp.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for case in cases:
            split = args.inputs / case["split"]
            path = prepare_one(case, split if split.is_dir() else args.inputs, None)
            row = benchmark(case, path, dll, args.rounds, rng, stream, writer)
            rows.append(row)
            print(len(rows), case["case"], row["replayed"], row["group32_ms"],
                  row["tiled_ms"], flush=True)
    write_csv(args.output/"case-medians.csv", rows)
    report = {"all": summarize(rows)}
    for k in sorted({int(r["k"]) for r in rows}):
        report[str(k)] = summarize([r for r in rows if int(r["k"]) == k])
    print(json.dumps(report, indent=2))
    (args.output/"summary.json").write_text(json.dumps(report, indent=2))
    temp.rename(args.output/"rounds.csv")


if __name__ == "__main__":
    main()
