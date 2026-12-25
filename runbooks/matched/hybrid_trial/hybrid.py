"""Interleaved resident hybrid, with a fresh dispatch and output check per call."""
import argparse
import csv
import ctypes as C
import json
import math
from pathlib import Path
import random
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from eft_gram import identity, edge
from paired import POLICY, SEED, check, load, measure
from run_matched import digest, prepare_one, write_csv
from selector_trial import upload

METHODS = ("global", "group32", "hist32", "layout", "tiled", "shape", "hybrid")
PATHS = {**POLICY, 100: "tiled", 101: "gram"}
FIELDS = ("case", "m", "n", "k", "rep", "position", "method", "ms", "checked", "full_checked",
          "mismatches", "full_mismatches", "selected", "identity_check", "replayed")


def run(dll, ptr, method):
    ms = C.c_double()
    stats = (C.c_uint*5)()
    check(dll.hybrid_run(ptr, METHODS.index(method), C.byref(ms), stats))
    if not math.isfinite(ms.value) or ms.value <= 0:
        raise ArithmeticError("invalid wall clock")
    return dict(ms=f"{ms.value:.6f}", mismatches=stats[0], full_mismatches=stats[1],
                selected=PATHS[stats[2]], identity_check=stats[3],
                replayed=stats[4] if stats[2] >= 100 else "")


def audit(rows, m, n, k, reason):
    area = ((m+15)//16) * ((n+15)//16) * 256
    use_eft = (k <= 96 and area <= 2**22 or k <= 224 and area <= 384*1024
               or k <= 256 and area <= 2**16)
    layout = rows["layout"]["selected"]
    if k > 256 and layout != rows["hist32"]["selected"]:
        raise ArithmeticError("long product policy changed")
    expected = {"global": "global", "group32": "group32", "tiled": "tiled",
                "shape": "tiled" if use_eft else layout}
    expected["hybrid"] = "gram" if use_eft and reason == 0 else expected["shape"]
    for method, path in expected.items():
        if rows[method]["selected"] != path:
            raise ArithmeticError(f"{method} selected {rows[method]['selected']} instead of {path}")
    gpu_flag = 0 if not use_eft or m != n else (1 if reason == 0 else 2)
    for method, row in rows.items():
        if row["identity_check"] != (gpu_flag if method == "hybrid" else 0):
            raise ArithmeticError("unexpected GPU identity decision")
        if row["selected"] == "tiled" and row["replayed"] != rows["tiled"]["replayed"]:
            raise ArithmeticError("general fallback count changed")
    if gpu_flag == 1:
        lower = rows["hybrid"]["replayed"]
        full = rows["tiled"]["replayed"]
        if not (lower <= full <= 2*lower and 2*lower-full <= n):
            raise ArithmeticError("invalid triangular replay count")


def trial(dll, case, path, rounds, rng, writer, stream):
    reason = identity(path, case)
    m, n, k = (int(case[f]) for f in ("m", "n", "k"))
    ptr = upload(case, path, dll)
    times = {key: [] for key in METHODS}
    paths = {}
    try:
        frozen = measure(dll, ptr, -1)
        if frozen["mismatches"] or frozen["full_mismatches"]:
            raise ArithmeticError("uniform reference failed")
        for rep in range(rounds):
            rows = {}
            order = list(METHODS)
            rng.shuffle(order)
            for pos, method in enumerate(order):
                data = run(dll, ptr, method)
                writer.writerow(dict(case=case["case"], m=m, n=n, k=k, rep=rep, position=pos,
                                     method=method, checked=case["references"], full_checked=m*n, **data))
                stream.flush()
                if data["mismatches"] or data["full_mismatches"]:
                    raise ArithmeticError(f"{case['case']} {method}: {data}")
                pair = (data["selected"], data["replayed"])
                if paths.setdefault(method, pair) != pair:
                    raise ArithmeticError("selection or repairs changed between rounds")
                times[method].append(float(data["ms"]))
                rows[method] = data
            audit(rows, m, n, k, reason)
    finally:
        dll.matched_close(ptr)
    return dict(case, outputs=m*n, is_gram=int(reason == 0), identity_check=rows["hybrid"]["identity_check"],
                tiled_replays=paths["tiled"][1], hybrid_replays=paths["hybrid"][1],
                **{m+"_selected": pair[0] for m, pair in paths.items()},
                **{m+"_ms": median(values) for m, values in times.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "inputs", "lib", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=11)
    args = parser.parse_args()
    with args.manifest.open(newline="") as f:
        cases = list(csv.DictReader(f))
    if not cases or len({c["case"] for c in cases}) != len(cases) or args.rounds < 1:
        parser.error("expected unique inputs and positive rounds")
    dll = load(args.lib)
    dll.hybrid_run.argtypes = [C.c_void_p, C.c_int, C.POINTER(C.c_double), C.POINTER(C.c_uint)]
    dll.hybrid_run.restype = C.c_char_p
    rng = random.Random(SEED)
    rng.shuffle(cases)
    args.output.mkdir(parents=True, exist_ok=False)
    files = [p for p in HERE.iterdir() if p.suffix in {".py", ".cuh", ".cu", ".hpp", ".sh"}]
    info = dict(cases=cases, seed=SEED, methods=METHODS, rounds=args.rounds, build=dll.config,
                manifest=digest(args.manifest), sources={p.name: digest(p) for p in sorted(files)})
    (args.output/"provenance.json").write_text(json.dumps(info, indent=2))
    with (args.output/"edges.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for size, reason in ((17, 0), (18, 0), (17, 1), (17, 2)):
            path = args.output/f"edge-{size}-{reason}.bin"
            case = edge(path, size, reason)
            if identity(path, case) != reason:
                raise ArithmeticError("invalid signed-zero or partial-tile control")
            control = trial(dll, case, path, 1, random.Random(SEED), writer, stream)
            if not 0 < control["hybrid_replays"] < control["outputs"]:
                raise ArithmeticError("control must exercise exact fallback and filter")
    rows = []
    temp = args.output/"rounds.inprogress.csv"
    with temp.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for case in cases:
            split = args.inputs/case["split"]
            path = prepare_one(case, split if split.is_dir() else args.inputs, None)
            row = trial(dll, case, path, args.rounds, rng, writer, stream)
            rows.append(row)
            print(row["case"], row["hybrid_selected"], row["hybrid_ms"], flush=True)
    write_csv(args.output/"case-medians.csv", rows)
    totals = {name: sum(row[name+"_ms"] for row in rows) for name in METHODS}
    wins = {name: sum(row["hybrid_ms"] < row[name+"_ms"] for row in rows) for name in METHODS[:-1]}
    report = dict(cases=len(rows), total_ms=totals, hybrid_wins=wins)
    print(json.dumps(report, indent=2))
    (args.output/"summary.json").write_text(json.dumps(report, indent=2))
    temp.rename(args.output/"rounds.csv")


if __name__ == "__main__":
    main()
