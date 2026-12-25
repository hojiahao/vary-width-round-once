"""Paired resident timing of eight policies and an optional short-dot candidate.

Build with the joint flags in run_variants.sh, adding -DOZAKI_ENABLE_HISTOGRAM_SELECTOR
and -DOZAKI_ENABLE_PLANNER_TIMING. Compile selector_trial.cu in place of paired.cu.
Run selector_trial.py --lib selector_trial.so --inputs inputs --manifest inputs.csv
--output results. The manifest uses the matched-inputs.csv columns.

ms includes dispatch, scans, host planning, execution and synchronization. planning_us
is the host plan construction inside GpuMethods. stream_ms spans the full CUDA event
interval, including idle time during planning. These intervals overlap.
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
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paired import POLICY, SEED, check, load, measure
from run_matched import ROUNDS, digest, prepare_one, write_csv


FIXED = ("global", "group8", "group32")
METHODS = FIXED + ("auto", "auto_hist", "auto_hist32", "shape", "width")
WITH_SHORT_DOT = METHODS + ("short_dot",)
SHORT_DOT_Q = 25
TIMINGS = ("ms", "planning_us", "stream_ms")
CALIBRATION = "9f1e4ab1a64299095ba1f50b2f8056e83214884db1bd480fc6490f5797d57bcb"
FIELDS = ("case", "m", "n", "k", "rep", "position", "method", "checked", "full_checked",
          *TIMINGS, "selected", "mismatches", "full_mismatches", "batches", "channels",
          "fallbacks", "uniform_q")


def upload(case, path, dll):
    m, n, k, count = (int(case[key]) for key in ("m", "n", "k", "references"))
    if min(m, n, k, count) < 1 or max(m, n, k, count) >= 2**31 or not count <= m*n < 2**32:
        raise ValueError(f"unsupported dimensions: {path}")
    ptr = C.c_void_p()
    offset = 16 + 8*(m+n)*k
    with path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_COPY) as raw:
        if len(raw) != offset + 16*count or struct.unpack_from("<IIII", raw) != (m, n, k, count):
            raise ValueError(f"invalid file size or header: {path}")
        witnesses = {struct.unpack_from("<Q", raw, i)[0] for i in range(offset, len(raw), 16)}
        if len(witnesses) != count or max(witnesses) >= m*n:
            raise ValueError(f"invalid reference coordinates: {path}")
        check(dll.matched_open(C.byref(ptr), m, n, k, count,
                               C.addressof(C.c_char.from_buffer(raw, 16))))
    return ptr


def timing(dll, data, method):
    times = (C.c_double * 3)()
    stats = (C.c_int * 7)()
    check(dll.selector_run(data, WITH_SHORT_DOT.index(method), times, stats))
    ms, planning_us, stream_ms = times
    sampled, differing, selected, batches, channels, fallbacks, q = stats
    if not all(map(math.isfinite, times)) or min(ms, stream_ms) <= 0 or not 0 <= planning_us <= 1000*ms:
        raise ArithmeticError(f"invalid intervals: {list(times)}")
    return dict(ms=f"{ms:.6f}", planning_us=f"{planning_us:.3f}", stream_ms=f"{stream_ms:.6f}",
                selected=POLICY[selected], mismatches=sampled, full_mismatches=differing,
                batches=batches, channels=channels, fallbacks=fallbacks, uniform_q=q)


def verify_round(rows, k):
    choices = {method: row["selected"] for method, row in rows.items()}
    if any(choices[m] != m for m in FIXED) or choices["auto"] not in FIXED[:2]:
        raise ValueError(f"invalid plan: {choices}")
    if choices["auto_hist"] != choices["auto"] or choices["auto_hist32"] not in (choices["auto"], "group32"):
        raise ValueError(f"histogram decision drift: {choices}")
    q = int(rows["global"]["uniform_q"])
    if "short_dot" in choices:
        expected = choices["auto_hist32"]
        if expected == "global" and k <= 256 and q >= SHORT_DOT_Q:
            expected = "group32"
        if choices["short_dot"] != expected:
            raise ValueError(f"short-dot decision drift: {choices}")
    if choices["width"] != ("group32" if q < 0 or q >= 32 or k <= 256 else "global"):
        raise ValueError(f"width decision drift: {choices}")
    for method, row in rows.items():
        selected = choices[method]
        if selected not in FIXED or int(row["uniform_q"]) != q:
            raise ValueError(f"inconsistent selection or q: {row}")
        if any(row[key] != rows[selected][key] for key in ("batches", "channels", "fallbacks")):
            raise ValueError(f"work differs from selected fixed plan: {row}")


def benchmark(case, path, dll, rounds, rng, stream, writer, methods=METHODS):
    m, n, k = (int(case[key]) for key in ("m", "n", "k"))
    data = upload(case, path, dll)
    reports = {method: [] for method in methods}
    try:
        reference = measure(dll, data, -1)
        if reference["mismatches"] or reference["full_mismatches"]:
            raise ArithmeticError(f"uniform reference failed: {case['case']}")
        for rep in range(rounds):
            order = list(methods)
            rng.shuffle(order)
            current = {}
            for position, method in enumerate(order):
                row = timing(dll, data, method)
                writer.writerow(dict(case=case["case"], m=m, n=n, k=k, rep=rep, position=position,
                                     method=method, checked=case["references"], full_checked=m*n, **row))
                stream.flush()
                if row["mismatches"] or row["full_mismatches"]:
                    raise ArithmeticError(f"{case['case']} {rep} {method}: {row}")
                current[method] = row
                reports[method].append(row)
            verify_round(current, k)
    finally:
        dll.matched_close(data)
    result = dict(case)
    for method, rows in reports.items():
        if len({(r["selected"], r["uniform_q"]) for r in rows}) != 1:
            raise ValueError(f"inconsistent decisions: {case['case']} {method}")
        result[method+"_selected"] = rows[0]["selected"]
        for key in TIMINGS:
            result[method+"_"+key] = median(float(r[key]) for r in rows)
    result["uniform_q"] = reports["global"][0]["uniform_q"]
    result["best3_ms"] = min(result[m+"_ms"] for m in FIXED)
    return result


def summarize(rows, methods=METHODS):
    groups = [("all", "all", rows)]
    for field in ("split", "distribution"):
        for value in sorted({r[field] for r in rows}):
            groups.append((field, value, [r for r in rows if r[field] == value]))
    summaries = []
    for field, value, cases in groups:
        for plan in methods:
            times = [r[plan+"_ms"] for r in cases]
            losses = [t-row["best3_ms"] for t, row in zip(times, cases)]
            regret = sorted(100*d/row["best3_ms"] for d, row in zip(losses, cases))
            summaries.append(dict(group=field, family=value, method=plan, cases=len(cases),
                                  sum_ms=sum(times), sum_planning_us=sum(r[plan+"_planning_us"] for r in cases),
                                  faster_than_32=sum(t < r["group32_ms"] for t, r in zip(times, cases)),
                                  median_pct=median(regret), p95_pct=regret[math.ceil(.95*len(cases))-1],
                                  gt10=sum(v > 10 for v in regret), worst_loss_ms=max(losses),
                                  worst_pct=max(regret)))
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("matched-inputs.csv"))
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--lib", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--short-dot", action="store_true", help="include the candidate as a ninth policy")
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    args = parser.parse_args()
    with args.manifest.open(newline="") as stream:
        manifest = list(csv.DictReader(stream))
    for pattern in args.case:
        if not any(fnmatchcase(c["case"], pattern) for c in manifest):
            parser.error(f"unmatched case: {pattern}")
    cases = [c for c in manifest if not args.case or any(fnmatchcase(c["case"], p) for p in args.case)]
    if not cases or len({r["case"] for r in cases}) != len(cases) or args.rounds < 1:
        parser.error("require distinct, nonempty cases and positive rounds")
    dll = load(args.lib)
    methods = WITH_SHORT_DOT if args.short_dot else METHODS
    if args.short_dot and (not hasattr(dll, "selector_short_dot_cutoff")
                           or dll.selector_short_dot_cutoff() != SHORT_DOT_Q):
        parser.error("rebuild selector_trial.cu with the matching short-dot selector")
    if (dll.config["barrett"], dll.config["channels"]) != (1, 4):
        parser.error("expected joint packing build")
    dll.selector_run.argtypes = [C.c_void_p, C.c_int, C.POINTER(C.c_double), C.POINTER(C.c_int)]
    dll.selector_run.restype = C.c_char_p
    rng = random.Random(SEED)
    rng.shuffle(cases)
    args.output.mkdir(parents=True, exist_ok=False)
    info = dict(seed=SEED, rounds=args.rounds, cases=cases, build=dll.config, methods=methods,
                manifest_sha256=digest(args.manifest), calibration_sha256=CALIBRATION,
                trial_sha256=digest(Path(__file__)), timing=__doc__)
    if args.short_dot:
        info.update(short_dot_cutoff=SHORT_DOT_Q, library_sha256=digest(args.lib))
    (args.output/"provenance.json").write_text(json.dumps(info, indent=2))
    temporary = args.output/"rounds.inprogress.csv"
    rows = []
    with temporary.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        for case in cases:
            split = args.inputs / case["split"]
            path = prepare_one(case, split if split.is_dir() else args.inputs, None)
            row = benchmark(case, path, dll, args.rounds, rng, stream, writer, methods)
            rows.append(row)
            print(f"{len(rows)}/{len(cases)} {case['case']} all checks passed", flush=True)
    write_csv(args.output/"case-medians.csv", rows)
    write_csv(args.output/"summary.csv", summarize(rows, methods))
    temporary.rename(args.output/"rounds.csv")


if __name__ == "__main__":
    main()
