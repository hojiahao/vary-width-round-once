"""Whole-product selection between shared packing and local certified repair.

Run from the repository root with the original 51 hashed binary inputs:
    python3 -B runbooks/selector-transfer/product_gate.py run CASES MODEL RESULTS --sm 80
    python3 -B runbooks/selector-transfer/product_gate.py check RESULTS
    python3 -B runbooks/selector-transfer/product_gate.py estimate ARCHIVE/planning.csv

The first local call includes tuning. Three paired whole products per arm
select the policy for the identical resident operands. Each subsequent round
executes the two controls and an independent call of the frozen policy.
"""
import argparse
import csv
import ctypes as C
import json
import math
import os
from pathlib import Path
import random
import re
from statistics import median
import subprocess
from time import perf_counter

from guarded_repeat import (CERTIFIED, PILOTS, check, choose, digest, load,
                            prepare_one, upload, verify)
from run_matched import read_manifest, write_csv

HERE = Path(__file__).resolve().parent
JOINT, LOCAL, GATE = "auto-joint", "auto-repair", "product-gate"
SEED = 47219


def compiler(sm):
    return ["nvcc", "-std=c++17", "-O3", f"-arch=sm_{sm}", "--shared", "-Xcompiler=-fPIC",
            f"-I{HERE.parents[1] / 'src/cuda'}", f"-I{HERE}", "-DOZAKI_ENABLE_ADAPTIVE_SELECTOR",
            "-DOZAKI_ENABLE_DIRECT_CRT=1", "-DOZAKI_GARNER_RECIPROCAL=1", "-DOZAKI_TILED_WIDE=1",
            "-DOZAKI_ENABLE_MERGED_WIDE", "-DOZAKI_ENABLE_INTERVAL_FILTER",
            "-DOZAKI_ENABLE_VECTOR_PACK", "-DOZAKI_PACK_BARRETT=1", "-DOZAKI_PACK_CHANNELS=4",
            HERE / "product_gate.cu"]


def build(library, sm):
    library.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([*compiler(sm), "-lcublas", "-o", library], check=True)


def select(pilots):
    # Reuse the existing median and stable-queue guard. Its historical
    # certified arm name is internal. Local search can use 18, 20 or 22 here.
    mapped = [dict(r, method=CERTIFIED if r["method"] == LOCAL else JOINT) for r in pilots]
    return LOCAL if choose(mapped, JOINT, True) == CERTIFIED else JOINT


def archived_calls(path):
    """Validate the original 11 rounds and return each arm in repetition order."""
    cases = {r["case"]: r for r in read_manifest()}
    times = {(name, arm): {} for name in cases for arm in (JOINT, LOCAL)}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            if row["method"] not in (JOINT, LOCAL):
                continue
            name, rep = row["case"], int(row["rep"])
            calls = times[name, row["method"]]
            if (rep in calls or any(row[key] != cases[name][key] for key in ("m", "n", "k"))
                    or row["checked"] != cases[name]["references"] or int(row["mismatches"])):
                raise ValueError(f"invalid archived call for {name}")
            ms = float(row["ms"])
            if not 0 < ms < math.inf:
                raise ValueError("invalid archived elapsed time")
            calls[rep] = ms
    if any(set(calls) != set(range(11)) for calls in times.values()):
        raise ValueError("expected all 11 measurements of each arm on each original input")
    return {key: [calls[i] for i in range(11)] for key, calls in times.items()}


def estimate(source, separate):
    # The archive has no per-repetition repair counts or independent gate
    # executions. Report this as a time-only counterfactual on fixed inputs.
    pilot = archived_calls(source)
    validation = archived_calls(separate) if separate else pilot
    start = 0 if separate else PILOTS
    if separate and digest(source) == digest(separate):
        raise ValueError("the separate timing archive repeats the pilot file")
    results = {JOINT: [], LOCAL: [], GATE: []}
    switched = improved = 0
    for case in read_manifest():
        name = case["case"]
        chosen = min((JOINT, LOCAL), key=lambda arm: median(pilot[name, arm][:PILOTS]))
        for arm in (JOINT, LOCAL):
            results[arm].append(median(validation[name, arm][start:]))
        results[GATE].append(results[chosen][-1])
        switched += chosen == LOCAL
        improved += results[GATE][-1] < results[JOINT][-1]
    totals = {key: math.fsum(values) for key, values in results.items()}
    savings = totals[JOINT] - totals[GATE]
    log = source.with_suffix(".log").read_text()
    tuning = [float(t) for t in re.findall(r"setup_ms=([\d.]+)", log)]
    if not tuning or len(re.findall(r"^completed ", log, re.M)) != len(results[JOINT]):
        raise ValueError("missing archived per-rectangle tuning records")
    pilot_ms = math.fsum(ms for values in pilot.values() for ms in values[:PILOTS])
    overhead = math.fsum(tuning) + pilot_ms
    # Estimate only. This omits the original untimed warm-up, ordinary
    # dispatch overhead outside the logged tuning regions and gate checks.
    print(json.dumps(dict(kind="retrospective-time-only", source=str(source),
                          test=str(separate or source), validation_rounds=11-start,
                          switched=switched, improved=improved, median_sums_ms=totals,
                          percent_saved=100*savings/totals[JOINT],
                          local_tuning_ms=math.fsum(tuning), pilot_ms=pilot_ms,
                          estimated_repetitions_to_recoup=math.floor(overhead/savings)+1
                          if savings > 0 else None)))


def schedule(index, rounds):
    rng = random.Random(SEED + index)
    yield "setup", -1, ["uniform", JOINT, LOCAL]
    for rep in range(PILOTS):
        order = [JOINT, LOCAL]
        if (rep + index) % 2:
            order.reverse()
        yield "pilot", rep, order
    for rep in range(rounds):
        order = [JOINT, LOCAL, GATE]
        rng.shuffle(order)
        yield "test", rep, order


def observe(lib, data, arm):
    policy = -1 if arm == "uniform" else lib.product_policy(arm == LOCAL)
    elapsed = C.c_double()
    stats = (C.c_uint * 6)()
    truncated, repairs = C.c_uint(), C.c_uint()
    before = perf_counter()
    check(lib.matched_run(data, policy, C.byref(elapsed), stats))
    wall = (perf_counter() - before) * 1000
    lib.product_counts(C.byref(truncated), C.byref(repairs))
    return dict(ms=elapsed.value, wall_ms=wall, mismatches=stats[0], full_mismatches=stats[1],
                batches=stats[3], channels=stats[4], truncated=truncated.value, replayed=repairs.value)


def validate(case, row):
    verify(row)
    count = int(case["m"]) * int(case["n"])
    if int(row["checked"]) != int(case["references"]) or int(row["full_checked"]) != count:
        raise ValueError("incorrect verification coverage")
    if not 0 <= int(row["replayed"]) <= count or not 0 <= int(row["truncated"]) <= count:
        raise ValueError("invalid repair record")
    if row["arm"] != LOCAL and (int(row["replayed"]) or int(row["truncated"])):
        raise ValueError("unexpected truncation in shared execution")
    if not float(row["ms"]) <= float(row["wall_ms"]) < math.inf:
        raise ValueError("invalid warm-up and verification time")


def benchmark(lib, folder, case, index, rounds, output):
    subdir = folder / case["split"]
    path = prepare_one(case, subdir if subdir.is_dir() else folder, None)
    data = upload(case, path, lib)
    pilots = []
    try:
        for phase, rep, methods in schedule(index, rounds):
            if phase == "test" and rep == 0:
                locked = select(pilots)
                print(json.dumps(dict(case=case["case"], selected=locked)), file=output, flush=True)
            for pos, method in enumerate(methods):
                arm = locked if method == GATE else method
                row = dict(case=case["case"], phase=phase, rep=rep, position=pos, method=method,
                           arm=arm, checked=int(case["references"]),
                           full_checked=int(case["m"]) * int(case["n"]), **observe(lib, data, arm))
                print(json.dumps(row, allow_nan=False), file=output, flush=True)
                validate(case, row)
                if phase == "pilot":
                    pilots.append(row)
    finally:
        lib.matched_close(data)


def summarize(records, case, index, rounds):
    pilots = []
    times = {JOINT: [], LOCAL: [], GATE: []}
    setup = {}
    for phase, rep, methods in schedule(index, rounds):
        if phase == "test" and rep == 0:
            locked = select(pilots)
            if next(records) != dict(case=case["case"], selected=locked):
                raise ValueError("selection disagrees with the recorded pilots")
        for pos, method in enumerate(methods):
            row = next(records)
            arm = locked if method == GATE else method
            key = tuple(row[k] for k in ("case", "phase", "rep", "position", "method", "arm"))
            if key != (case["case"], phase, rep, pos, method, arm):
                raise ValueError(f"unexpected call {key}")
            validate(case, row)
            if phase == "setup":
                setup[method] = row["wall_ms"]
            elif phase == "pilot":
                pilots.append(row)
            else:
                times[method].append(row["ms"])
    return dict(case=case["case"], selected=locked, rounds=rounds,
                uniform_reference_wall_ms=setup["uniform"], joint_setup_wall_ms=setup[JOINT],
                local_setup_wall_ms=setup[LOCAL], pilot_wall_ms=sum(r["wall_ms"] for r in pilots),
                pilot_product_ms=sum(r["ms"] for r in pilots),
                **{method: median(values) for method, values in times.items()})


def replay(root):
    meta = json.loads((root / "protocol.json").read_text())
    cases = read_manifest()
    if (meta["cases"] != cases or meta["pilots"] != PILOTS or meta["rounds"] < 1 or meta["seed"] != SEED
            or digest(root / "model.txt") != meta["model"]):
        raise ValueError("invalid measurement protocol")
    with (root / "measurements.jsonl").open() as stream:
        records = map(json.loads, stream)
        rows = [summarize(records, case, index, meta["rounds"]) for index, case in enumerate(cases)]
        if next(records, None) is not None:
            raise ValueError("extra measurements")
    summary = root / "summary.csv"
    if summary.exists():
        with summary.open() as stream:
            if list(csv.DictReader(stream)) != [{k: str(v) for k, v in r.items()} for r in rows]:
                raise ValueError("summary differs from recorded measurements")
    else:
        write_csv(summary, rows)
    for key in (JOINT, LOCAL, GATE, "joint_setup_wall_ms", "local_setup_wall_ms", "pilot_wall_ms"):
        print(key, "sum of ms", round(math.fsum(r[key] for r in rows), 6))
    print("Local repair selected", sum(r["selected"] == LOCAL for r in rows), "of", len(rows))


def run(args):
    if args.rounds < 1:
        raise ValueError("positive test round count required")
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    if (root / "protocol.json").exists():
        raise FileExistsError("use fresh output for new measurements")
    libpath = args.lib or root / "product_gate.so"
    if not args.lib:
        build(libpath, args.sm)
    (root / "model.txt").write_bytes(args.model.read_bytes())
    os.environ["OZAKI_TIME_MODEL"] = str((root / "model.txt").resolve())
    lib = load(libpath)
    lib.product_policy.argtypes = [C.c_int]
    lib.product_policy.restype = C.c_int
    lib.product_counts.argtypes = [C.POINTER(C.c_uint), C.POINTER(C.c_uint)]
    lib.product_counts.restype = None
    cases = read_manifest()
    protocol = dict(cases=cases, library=lib.config, rounds=args.rounds, pilots=PILOTS,
                    model=digest(root / "model.txt"), seed=SEED)
    (root / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    with (root / "measurements.jsonl").open("x") as stream:
        for index, case in enumerate(cases):
            benchmark(lib, args.cases, case, index, args.rounds, stream)
            print(index + 1, "of", len(cases), case["case"], flush=True)
    replay(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    compile_cmd = commands.add_parser("build")
    compile_cmd.add_argument("library", type=Path)
    compile_cmd.add_argument("--sm", type=int, default=80)
    live = commands.add_parser("run")
    live.add_argument("cases", type=Path)
    live.add_argument("model", type=Path)
    live.add_argument("output", type=Path)
    live.add_argument("--rounds", type=int, default=11)
    live.add_argument("--lib", type=Path)
    live.add_argument("--sm", type=int, default=80)
    commands.add_parser("check").add_argument("output", type=Path)
    old = commands.add_parser("estimate")
    old.add_argument("source", type=Path)
    old.add_argument("--separate", type=Path, help="new timings of the same inputs, all 11 rounds")
    options = parser.parse_args()
    if options.command == "build":
        build(options.library, options.sm)
    elif options.command == "run":
        run(options)
    elif options.command == "estimate":
        estimate(options.source, options.separate)
    else:
        replay(options.output)
