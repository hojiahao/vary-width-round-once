r"""Compare packing builds in one CUDA process on the original 51 products.

Run in the repository root, with the original hashed .bin files in inputs/.

    for variant in 01 11 04 12 14; do
        nvcc -std=c++17 -O3 -arch=sm_80 --cudart shared --shared \
          -Xcompiler=-fPIC,-fvisibility=hidden,-fvisibility-inlines-hidden,-fno-gnu-unique \
          -Xlinker=-Bsymbolic -Isrc/cuda -DOZAKI_PACK_BARRETT=${variant:0:1} \
          -DOZAKI_PACK_CHANNELS=${variant:1:1} runbooks/matched/paired.cu \
          -lcublas -o "p$variant.so"
    done
    python3 runbooks/matched/paired.py --inputs inputs --base p01.so \
      --variant barrett=p11.so --variant ch4=p04.so --variant b2=p12.so \
      --variant b4=p14.so --output runs/paired

Timing excludes the paired warmup, poisoning, and verification. Witnesses
are exact reference dots. Full comparisons use the original uniform path.
"""
import argparse
import csv
import ctypes as C
from fnmatch import fnmatchcase
import json
import math
import mmap
from pathlib import Path
import random
from statistics import median
import struct

from run_matched import ROUNDS, SPLITS, digest, prepare_one, read_manifest, write_csv


# Public values of ozbench::Method used by the matched library.
POLICY = {0: "global", 2: "group8", 3: "native", 4: "auto", 7: "group32"}
SEED = 47219


def check(error):
    if error:
        raise RuntimeError(error.decode())


def load(path):
    dll = C.CDLL(str(path.resolve()), mode=C.RTLD_LOCAL)
    ptr = C.c_void_p
    integer = C.c_int
    dll.matched_pack.argtypes = [C.POINTER(integer), C.POINTER(integer)]
    dll.matched_pack.restype = ptr
    dll.matched_open.argtypes = [C.POINTER(ptr), integer, integer, integer, integer, ptr]
    dll.matched_open.restype = C.c_char_p
    dll.matched_run.argtypes = [ptr, integer, C.POINTER(C.c_double), C.POINTER(C.c_uint)]
    dll.matched_run.restype = C.c_char_p
    dll.matched_close.argtypes = [ptr]
    dll.matched_close.restype = None
    barrett, channels = integer(), integer()
    dll.kernel = dll.matched_pack(C.byref(barrett), C.byref(channels))
    dll.config = {"barrett": barrett.value, "channels": channels.value,
                  "file": path.name, "sha256": digest(path)}
    return dll


def measure(dll, data, policy):
    ms = C.c_double()
    stats = (C.c_uint * 6)()
    check(dll.matched_run(data, policy, C.byref(ms), stats))
    sampled, differing, selected, batches, channels, fallbacks = stats
    if not math.isfinite(ms.value) or ms.value <= 0:
        raise ValueError("invalid timing")
    return dict(ms=f"{ms.value:.6f}", selected=POLICY[selected], mismatches=sampled,
                full_mismatches=differing, batches=batches, channels=channels, fallbacks=fallbacks)


def benchmark(case, path, builds, rounds, writer, stream, cross_plan=None):
    m, n, k, count = (int(case[key]) for key in ("m", "n", "k", "references"))
    base = builds["auto"]
    methods = {name: (lib, 4) for name, lib in builds.items()}
    methods.update({POLICY[key]: (base, key) for key in (0, 7, 3)})
    if cross_plan:
        for key in (0, 2, 7):
            methods[cross_plan + "_" + POLICY[key]] = (builds[cross_plan], key)
    data = C.c_void_p()
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY) as raw:
        if struct.unpack_from("<IIII", raw) != (m, n, k, count):
            raise ValueError("input header differs from manifest")
        check(base.matched_open(C.byref(data), m, n, k, count,
                                C.addressof(C.c_char.from_buffer(raw, 16))))
    try:
        reference = measure(base, data, -1)
        if reference["mismatches"] or reference["full_mismatches"]:
            raise ArithmeticError(f"{case['case']}: invalid uniform reference")
        rng = random.Random(SEED)
        order = list(methods)
        selection = None
        values = {name: [] for name in methods}
        for rep in range(rounds):
            rng.shuffle(order)
            for pos, name in enumerate(order):
                dll, policy = methods[name]
                row = measure(dll, data, policy)
                writer.writerow([case["case"], m, n, k, rep, pos, name, count, m*n, *row.values()])
                stream.flush()
                if policy != 3 and (row["mismatches"] or row["full_mismatches"]):
                    raise ArithmeticError(f"{case['case']} {rep} {name}: {row}")
                if policy == 4:
                    selection = selection or row["selected"]
                    if selection not in ("global", "group8") or selection != row["selected"]:
                        raise ValueError("packing variants changed the frozen plan")
                values[name].append(float(row["ms"]))
        return {name: median(items) for name, items in values.items()}
    finally:
        for name, lib in builds.items():
            if name != "auto":
                lib.matched_close(None)
        base.matched_close(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--variant", action="append", default=[], metavar="NAME=LIB.SO")
    parser.add_argument("--cross-plan", help="also measure uniform, 8- and 32-bit plans with this variant")
    parser.add_argument("--case", action="append", default=[], help="case name or quoted shell glob")
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.rounds <= 0:
        parser.error("positive round count required")
    manifest = read_manifest()
    for pattern in args.case:
        if not any(fnmatchcase(c["case"], pattern) for c in manifest):
            parser.error(f"no matched input for {pattern}")
    cases = sorted((c for c in manifest if not args.case or
                    any(fnmatchcase(c["case"], pattern) for pattern in args.case)),
                   key=lambda c: (SPLITS.index(c["split"]), c["case"]))
    builds = {"auto": load(args.base)}
    if (builds["auto"].config["barrett"], builds["auto"].config["channels"]) != (0, 1):
        parser.error("baseline must use the original packing path")
    for spec in args.variant:
        name, sep, path = spec.partition("=")
        if not sep or not name.isidentifier() or name in builds or name in POLICY.values():
            parser.error(f"invalid or duplicate variant {spec}")
        builds[name] = load(Path(path))
    if args.cross_plan:
        if args.cross_plan not in builds:
            parser.error("--cross-plan requires a registered build")
        if any(args.cross_plan + "_" + name in builds for name in POLICY.values()):
            parser.error("a variant name conflicts with the requested plan comparison")
    if len({lib.kernel for lib in builds.values()}) != len(builds):
        raise RuntimeError("two libraries resolve to the same packing kernel")
    args.output.mkdir(parents=True, exist_ok=False)
    info = dict(seed=SEED, rounds=args.rounds, cases=cases,
                builds={name: lib.config for name, lib in builds.items()})
    if args.cross_plan:
        info["cross_plan"] = args.cross_plan
    (args.output / "provenance.json").write_text(json.dumps(info, indent=2))
    timings = []
    temporary = args.output / "rounds.inprogress.csv"
    with temporary.open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("case", "m", "n", "k", "rep", "position", "method", "checked", "full_checked",
                         "ms", "selected", "mismatches", "full_mismatches", "batches", "channels", "fallbacks"))
        for case in cases:
            folder = args.inputs / case["split"]
            path = prepare_one(case, folder if folder.is_dir() else args.inputs, None)
            times = benchmark(case, path, builds, args.rounds, writer, stream, args.cross_plan)
            timings.append((case["distribution"], times))
            print(f"{len(timings)}/{len(cases)} {case['case']} {times}", flush=True)
    temporary.rename(args.output / "rounds.csv")
    rows = []
    for family in ("all", "plain", "rowscaled", "sparsehard"):
        subset = [t for dist, t in timings if family in ("all", dist)]
        if subset:
            rows.append(dict(family=family, cases=len(subset),
                             **{name+"_ms": f"{sum(t[name] for t in subset):.6f}" for name in subset[0]}))
    write_csv(args.output / "summary.csv", rows)


if __name__ == "__main__":
    main()
