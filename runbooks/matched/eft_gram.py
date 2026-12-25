"""Compare four resident paths on strictly verified Gram products, all K by default."""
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
from eft_tiled import FIELDS, SEED, check, digest, load, measure, prepare_one, tiled, upload, write_csv


METHODS = ("global", "group32", "tiled", "gram")
REASONS = ("", "non_square", "different_bits")


def identity(path, case):
    m, n, k = (int(case[key]) for key in ("m", "n", "k"))
    if m != n:
        return 1
    with path.open("rb") as left, path.open("rb") as right:
        left.seek(16)
        right.seek(16 + m*k*8)
        for offset in range(0, m*k*8, 1 << 20):
            size = min(1 << 20, m*k*8 - offset)
            if left.read(size) != right.read(size):
                return 2
    return 0


def gram(dll, ptr, reason=0):
    ms = C.c_double()
    stats = (C.c_uint * 4)()
    check(dll.gram_run(ptr, C.byref(ms), stats))
    if stats[3] != reason:
        raise ArithmeticError(f"host and GPU Gram checks disagree {reason} vs {stats[3]}")
    if reason:
        if ms.value != 0:
            raise ArithmeticError("timing for invalid Gram product")
        return None
    if not math.isfinite(ms.value) or ms.value <= 0:
        raise ArithmeticError("invalid Gram timing")
    return dict(ms=f"{ms.value:.6f}", mismatches=stats[0], full_mismatches=stats[1], replayed=stats[2])


def edge(path, size, reason):
    basis = [(0., 0., 0., 0., 0.), (1., 1., 0., 0., 0.), (1., -1., 0., 0., 0.),
             (2.**500, 0., 0., 0., 0.), (0., 0., 2.**-1074, 0., 0.),
             (0., 0., -.5, 0., 0.), (1., 2.**-53, 0., 0., 0.)]
    left = (basis*3)[:size]
    right = list(left)
    if reason == 1:
        right.pop()
    if reason == 2:
        right[-1] = (*right[-1][:4], -0.)
    spec = dict(case=path.stem, m=size, n=len(right), k=5, references=size*len(right))
    with path.open("xb") as f:
        f.write(struct.pack("<4I", size, len(right), 5, spec["references"]))
        for row in left+right:
            f.write(struct.pack("<5d", *row))
        for i, a in enumerate(left):
            for j, b in enumerate(right):
                total = sum(Fraction(x)*Fraction(y) for x, y in zip(a, b))
                f.write(struct.pack("<Qd", i*len(right)+j, float(total)))
    return spec


def trial(dll, case, path, rounds, rng, writer, stream, expected=None):
    reason = identity(path, case)
    if expected is not None and reason != expected:
        raise ValueError("incorrect Gram fixture")
    m, n, k = (int(case[field]) for field in ("m", "n", "k"))
    ptr = upload(case, path, dll)
    times = {method: [] for method in METHODS}
    repairs = {"tiled": set(), "gram": set()}
    try:
        if reason:
            gram(dll, ptr, reason)
            return dict(case=case["case"], skip=REASONS[reason])
        reference = measure(dll, ptr, -1)
        if reference["mismatches"] or reference["full_mismatches"]:
            raise ArithmeticError(f"bad uniform reference {case['case']}")
        for rep in range(rounds):
            order = list(METHODS)
            rng.shuffle(order)
            for pos, method in enumerate(order):
                if method == "gram":
                    data = gram(dll, ptr)
                elif method == "tiled":
                    data = tiled(dll, ptr)
                else:
                    data = measure(dll, ptr, 7 if method == "group32" else 0)
                    if data["selected"] != method:
                        raise ArithmeticError("fixed policy changed")
                writer.writerow(dict(case=case["case"], m=m, n=n, k=k, rep=rep, position=pos,
                                     method=method, checked=case["references"], full_checked=m*n,
                                     mismatches=data["mismatches"], full_mismatches=data["full_mismatches"],
                                     replayed=data.get("replayed", ""), ms=data["ms"]))
                stream.flush()
                if data["mismatches"] or data["full_mismatches"]:
                    raise ArithmeticError(f"{case['case']} {method}: {data}")
                if method in repairs:
                    repairs[method].add(data["replayed"])
                times[method].append(float(data["ms"]))
    finally:
        dll.matched_close(ptr)
    if not all(len(v) == 1 for v in repairs.values()):
        raise ArithmeticError("non-deterministic fallback count")
    lower, full = repairs["gram"].pop(), repairs["tiled"].pop()
    if not (0 <= lower <= n*(n+1)//2 and lower <= full <= 2*lower and 2*lower-full <= n):
        raise ArithmeticError(f"unexpected symmetric replay counts {lower}, {full}")
    return dict(case, outputs=m*n, lower_dots=n*(n+1)//2, gram_replayed=lower, tiled_replayed=full,
                **{name+"_ms": median(samples) for name, samples in times.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "inputs", "lib", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=7)
    args = parser.parse_args()
    with args.manifest.open(newline="") as f:
        cases = list(csv.DictReader(f))
    if not cases or len({c["case"] for c in cases}) != len(cases) or args.rounds < 1:
        parser.error("expected unique inputs and positive rounds")
    dll = load(args.lib)
    for fn in (dll.tiled_run, dll.gram_run):
        fn.argtypes = [C.c_void_p, C.POINTER(C.c_double), C.POINTER(C.c_uint)]
        fn.restype = C.c_char_p
    rng = random.Random(SEED)
    rng.shuffle(cases)
    args.output.mkdir(parents=True, exist_ok=False)
    info = dict(cases=cases, seed=SEED, methods=METHODS, rounds=args.rounds, build=dll.config,
                manifest=digest(args.manifest), script=digest(Path(__file__)),
                kernel=digest(HERE/"eft_gram.cu"), control=digest(HERE/"eft_tiled.cu"))
    (args.output/"provenance.json").write_text(json.dumps(info, indent=2))
    controls = []
    with (args.output/"edges.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for size, reason in ((17, 0), (18, 0), (17, 1), (17, 2)):
            path = args.output/f"edge-{size}-{reason}.bin"
            case = edge(path, size, reason)
            res = trial(dll, case, path, 1, random.Random(SEED), writer, stream, reason)
            if not reason and not 0 < res["gram_replayed"] < res["lower_dots"]:
                raise ArithmeticError("edge failed to exercise both paths")
            controls.append(res)
    (args.output/"controls.json").write_text(json.dumps(controls, indent=2))
    rows, skipped = [], []
    temp = args.output/"rounds.inprogress.csv"
    with temp.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for case in cases:
            split = args.inputs/case["split"]
            path = prepare_one(case, split if split.is_dir() else args.inputs, None)
            row = trial(dll, case, path, args.rounds, rng, writer, stream)
            (skipped if "skip" in row else rows).append(row)
            print(row, flush=True)
    if rows:
        write_csv(args.output/"case-medians.csv", rows)
    total = {name: sum(row[name+"_ms"] for row in rows) for name in METHODS}
    report = dict(cases=len(rows), skipped=skipped, total_ms=total,
                  gram_wins=sum(r["gram_ms"] < min(r[m+"_ms"] for m in METHODS[:-1]) for r in rows))
    print(json.dumps(report, indent=2))
    (args.output/"summary.json").write_text(json.dumps(report, indent=2))
    temp.rename(args.output/"rounds.csv")


if __name__ == "__main__":
    main()
