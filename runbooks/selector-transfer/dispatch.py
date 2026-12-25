"""Compare identical joint plans with stock and locally selected INT8 dispatch."""
import argparse
import csv
import ctypes as C
import json
import math
import os
from pathlib import Path
import random
from statistics import median
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "matched"))
from paired import check, load
from run_matched import ROUNDS, digest, prepare_one, read_manifest, write_csv
from selector_trial import upload

ARMS = ("standard", "tuned")
HOT = (4096, 1024, 4096)
LAYOUT = ("m", "n", "k", "batch", "stride_a", "stride_b", "rank", "available",
          "tested", "standard_ms", "best_ms")


def cases():
    def hot(case):
        return tuple(int(case[x]) for x in ("m", "n", "k")) == HOT
    return sorted(read_manifest(), key=hot, reverse=True)


def schedule(index):
    yield -1, "uniform"
    yield -1, "standard"
    yield -1, "tuned"
    rng = random.Random(47219 + index)
    for rep in range(ROUNDS):
        order = list(ARMS)
        rng.shuffle(order)
        for arm in order:
            yield rep, arm


def evaluate(lib, folder, case, index, stream):
    data = upload(case, prepare_one(case, folder, None), lib)
    try:
        for rep, arm in schedule(index):
            start = perf_counter()
            if arm != "uniform":
                check(lib.dispatch_mode(arm == "tuned"))
            policy = -1 if arm == "uniform" else lib.joint_policy()
            ms = C.c_double()
            stats = (C.c_uint * 6)()
            check(lib.matched_run(data, policy, C.byref(ms), stats))
            row = dict(case=case["case"], rep=rep, arm=arm, ms=ms.value,
                       wall_ms=1000 * (perf_counter() - start), stats=list(stats))
            if (rep, arm) == (-1, "tuned"):
                lines = lib.freeze_dispatch().decode().splitlines()
                row["plans"] = list(csv.DictReader(lines, fieldnames=LAYOUT))
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
            if stats[0] or stats[1]:
                raise ArithmeticError(f"bit mismatch in {row}")
    finally:
        lib.dispatch_close(data)


def run(args):
    lib = load(args.lib)
    lib.dispatch_mode.argtypes = [C.c_int]
    lib.dispatch_mode.restype = C.c_char_p
    lib.freeze_dispatch.restype = C.c_char_p
    lib.dispatch_close.argtypes = [C.c_void_p]
    lib.dispatch_close.restype = None
    args.output.mkdir(parents=True, exist_ok=False)
    model = args.output / "model.txt"
    model.write_bytes(args.model.read_bytes())
    os.environ["OZAKI_TIME_MODEL"] = str(model.resolve())
    protocol = dict(cases=cases(), library=lib.config, model=digest(model), rounds=ROUNDS)
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    with (args.output / "measurements.jsonl").open("x") as stream:
        for index, case in enumerate(cases()):
            evaluate(lib, args.cases, case, index, stream)
            print(index + 1, case["case"], flush=True)


def summarize(records, index, case):
    timings = {arm: [] for arm in ARMS}
    reference = None
    for rep, arm in schedule(index):
        row = next(records)
        if (row["case"], row["rep"], row["arm"]) != (case["case"], rep, arm):
            raise ValueError("timing order differs from the frozen schedule")
        if not 0 < row["ms"] <= row["wall_ms"] < math.inf:
            raise ValueError("invalid duration")
        stats = row["stats"]
        if len(stats) != 6 or stats[:2] != [0, 0]:
            raise ValueError("failed exact witness or full-output comparison")
        if arm == "uniform":
            continue
        if reference is None:
            reference = stats[2:]
        if stats[2:] != reference:
            raise ValueError("partition or amount of modular work changed")
        if rep >= 0:
            timings[arm].append(row["ms"])
        elif arm == "tuned":
            setup = row["wall_ms"]
            plans = row["plans"]
            chosen = 0
            for p in plans:
                rank, available, tested = (int(p[key]) for key in ("rank", "available", "tested"))
                best, base = float(p["best_ms"]), float(p["standard_ms"])
                if not (-1 <= rank < available <= 8 and 0 <= tested <= available and
                        0 < best <= base < math.inf and (rank >= 0) == (best < base)):
                    raise ValueError("invalid pilot record")
                chosen += rank >= 0
    return dict(case=case["case"], group="hot" if index < 6 else "transfer",
                witnesses_per_call=case["references"], outputs_per_call=int(case["m"])*int(case["n"]),
                layouts=len(plans), lt_selected=chosen, setup_wall_ms=setup,
                **{arm: median(times) for arm, times in timings.items()})


def replay(root):
    plan = json.loads((root / "protocol.json").read_text())
    if (plan["cases"] != cases() or plan["rounds"] != ROUNDS or
            plan["model"] != digest(root / "model.txt")):
        raise ValueError("invalid protocol or model")
    with (root / "measurements.jsonl").open() as stream:
        records = map(json.loads, stream)
        rows = [summarize(records, i, case) for i, case in enumerate(cases())]
        if next(records, None) is not None:
            raise ValueError("unexpected extra records")
    summary = root / "summary.csv"
    if summary.exists():
        with summary.open() as stream:
            if list(csv.DictReader(stream)) != [{k: str(v) for k, v in r.items()} for r in rows]:
                raise ValueError("summary differs from replay")
    else:
        write_csv(summary, rows)
    for name, group in (("hot", rows[:6]), ("transfer", rows[6:]), ("all", rows)):
        baseline, selected = (math.fsum(r[key] for r in group) for key in ARMS)
        print(name, len(group), "standard and tuned ms", round(baseline, 6), round(selected, 6),
              "speedup", round(baseline/selected, 4), "Lt layouts", sum(r["lt_selected"] for r in group),
              "first tuned calls incl. setup and checks (ms)", round(sum(r["setup_wall_ms"] for r in group), 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    live = commands.add_parser("run")
    for key in ("cases", "model", "lib", "output"):
        live.add_argument(key, type=Path)
    commands.add_parser("check").add_argument("output", type=Path)
    options = parser.parse_args()
    if options.command == "run":
        run(options)
    replay(options.output)
