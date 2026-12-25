"""Opt-in repeated-input gate for the two verified 8192-square captures.

A cold request stays on the exact planner. The separate pilot cost buys
information only for future requests for the identical resident operands.
"""
import argparse
import csv
import ctypes as C
import json
import math
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "matched"))
from paired import check, digest, load, measure
from selector_trial import prepare_one, upload
from truncation.run import EXPECTED, run_one


PILOTS = 3
CERTIFIED = "certified_q20"


def verify(row):
    if int(row["mismatches"]) or int(row["full_mismatches"]):
        raise ArithmeticError("witness or full-output mismatch")
    if not math.isfinite(float(row["ms"])) or float(row["ms"]) <= 0:
        raise ValueError("invalid measured time")
    if row["method"] == CERTIFIED and not 0 <= int(row["replayed"]) <= 8192**2:
        raise ValueError("invalid repair count")


def choose(rows, exact, domain_checked):
    """Choose before validation. Neither a single pilot nor q20-center is eligible."""
    if not domain_checked:
        return exact
    paired = {name: [] for name in (exact, CERTIFIED)}
    for row in rows:
        if row["method"] in paired and int(row["rep"]) < PILOTS:
            verify(row)
            paired[row["method"]].append(row)
    for pilots in paired.values():
        if sorted(int(r["rep"]) for r in pilots) != list(range(PILOTS)):
            return exact
    if len({int(r["replayed"]) for r in paired[CERTIFIED]}) != 1:
        return exact
    # Measured time includes truncation, interval tests, queueing and
    # execution of every unresolved dot. Never replace the queue by a cap.
    cost = {name: median(float(r["ms"]) for r in pilots) for name, pilots in paired.items()}
    return CERTIFIED if cost[CERTIFIED] < cost[exact] else exact


def summary(case, rows, exact, selected):
    later = [r for r in rows if int(r["rep"]) >= PILOTS and r["method"] in {exact, CERTIFIED}]
    for row in later:
        verify(row)
    samples = {key: [float(r["ms"]) for r in later if r["method"] == key] for key in (exact, CERTIFIED)}
    if not samples[exact] or len(samples[exact]) != len(samples[CERTIFIED]):
        raise ValueError("incomplete validation pairs")
    return dict(case=case, control=exact, selected=selected, validation_pairs=len(samples[exact]),
                validation_median_ms={key: median(values) for key, values in samples.items()},
                pilot_timed_calls_ms=sum(float(r["ms"]) for r in rows if int(r["rep"]) < PILOTS
                                         and r["method"] in samples))


def replay(directory):
    """Retrospective gate check. The old control was auto_hist, not auto-dp."""
    meta = json.loads((directory / "provenance.json").read_text())
    if meta["inputs"] != EXPECTED:
        raise ValueError("the archived inputs differ")
    with (directory / "rounds.csv").open() as stream:
        table = list(csv.DictReader(stream))
    for case in EXPECTED:
        rows = [r for r in table if r["case"] == case and r["method"] in ("auto_hist", CERTIFIED)]
        for name in ("auto_hist", CERTIFIED):
            if sorted(int(r["rep"]) for r in rows if r["method"] == name) != list(range(meta["rounds"])):
                raise ValueError("incomplete archived measurements")
        chosen = choose(rows, "auto_hist", True)
        print(json.dumps(summary(case, rows, "auto_hist", chosen)))


def live(lib, inputs, output, rounds):
    dll = load(lib)
    dll.adaptive_policy_id.argtypes = []
    dll.adaptive_policy_id.restype = C.c_int
    dll.trunc_init.argtypes = [C.c_void_p]
    dll.trunc_init.restype = C.c_char_p
    dll.trunc_run.argtypes = [C.c_void_p, C.c_int, C.POINTER(C.c_double), C.POINTER(C.c_uint)]
    dll.trunc_run.restype = C.c_char_p
    dll.trunc_release.argtypes = []
    dll.trunc_release.restype = None
    policy = dll.adaptive_policy_id()
    with (inputs / "square8192.csv").open() as stream:
        cases = [r for r in csv.DictReader(stream) if r["case"] in EXPECTED]
    if len(cases) != len(EXPECTED) or {r["case"]: r["sha256"] for r in cases} != EXPECTED:
        raise ValueError("unexpected captures")
    with output.open("x") as out:
        def log(**fields):
            print(json.dumps(fields, allow_nan=False), file=out, flush=True)

        log(library=dll.config, model=digest(Path(os.environ["OZAKI_TIME_MODEL"])),
            pilots=PILOTS, repeats=rounds, inputs=EXPECTED)
        for case in cases:
            name = case["case"]
            path = prepare_one(case, inputs, None)
            data = upload(case, path, dll)
            try:
                before = perf_counter()
                verify(dict(method="global", **measure(dll, data, -1)))
                # Repeats are paired inside this one upload. The original
                # domain, shape, CRT capacity and exponent checks are mandatory.
                check(dll.trunc_init(data))
                rows = []
                for rep in range(rounds):
                    if rep == PILOTS:
                        selected = choose(rows, "auto-dp", True)
                        log(case=name, selected=selected, preparation_and_pilots_ms=1000*(perf_counter()-before))
                    methods = ["auto-dp", CERTIFIED]
                    # The deployed call and its paired counterfactual share one
                    # immutable upload. Alternate order during validation.
                    if rep >= PILOTS:
                        methods.sort(key=lambda name: name != selected)
                    if (rep if rep < PILOTS else rep - PILOTS) % 2:
                        methods.reverse()
                    for position, method in enumerate(methods):
                        if method == CERTIFIED:
                            result = run_one(dll, data, CERTIFIED)
                        else:
                            ms, stats = C.c_double(), (C.c_uint * 6)()
                            check(dll.matched_run(data, policy, C.byref(ms), stats))
                            result = dict(ms=ms.value, mismatches=stats[0], full_mismatches=stats[1],
                                          plan=stats[2], fallbacks=stats[5])
                        row = dict(case=name, rep=rep, position=position, method=method,
                                   deployed=rep >= PILOTS and method == selected, **result)
                        log(**row)
                        verify(row)
                        rows.append(row)
                log(**summary(name, rows, "auto-dp", selected))
            except Exception as error:
                log(case=name, error=str(error))
                raise
            finally:
                dll.trunc_release()
                dll.matched_close(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--replay", type=Path)
    mode.add_argument("--lib", type=Path)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    if args.replay:
        replay(args.replay)
    elif args.inputs and args.output and args.rounds > PILOTS:
        live(args.lib, args.inputs, args.output, args.rounds)
    else:
        parser.error("live mode needs --inputs, --output and at least four rounds")


if __name__ == "__main__":
    main()
