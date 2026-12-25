"""Resident paired probe for the frozen plain and row-scaled 8192 products."""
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
sys.path.insert(0, str(Path.cwd() / "runbooks/matched"))
from selector_trial import check, digest, load, measure, prepare_one, timing, upload


EXPECTED = {
    "rowscaled_8192_s272312": "bcde8c648d248d8e351b7ac05d3f424004313b2c4a0726151dcd303b5acf89d9",
    "plain_8192_s272312": "8fa7e7a0b89544f3a7f7e2c3e825dcfc283e6f6f67993d1b05b7ab38187153fb",
}
METHODS = ("global", "auto_hist", "uncertified_center", "certified_q20")
TIMES = ("ms", "scan_ms", "truncate_ms", "pack_ms", "gemm_ms", "crt_queue_ms", "repair_ms")
FIELDS = ("case", "rep", "position", "method", *TIMES, "replayed", "mismatches", "full_mismatches")


def bind():
    dll = load(HERE / "trunc.so")
    dll.selector_run.argtypes = [C.c_void_p, C.c_int, C.POINTER(C.c_double), C.POINTER(C.c_int)]
    dll.selector_run.restype = C.c_char_p
    dll.trunc_init.argtypes = [C.c_void_p]
    dll.trunc_init.restype = C.c_char_p
    dll.trunc_run.argtypes = [C.c_void_p, C.c_int, C.POINTER(C.c_double), C.POINTER(C.c_uint)]
    dll.trunc_run.restype = C.c_char_p
    dll.trunc_release.argtypes = []
    dll.trunc_release.restype = None
    return dll


def run_one(dll, data, name):
    if name in ("global", "auto_hist"):
        result = timing(dll, data, name)
        return {k: result[k] for k in ("ms", "mismatches", "full_mismatches")}
    times, counts = (C.c_double*7)(), (C.c_uint*3)()
    check(dll.trunc_run(data, int(name == "certified_q20"), times, counts))
    if not all(math.isfinite(x) and x >= 0 for x in times) or min(times[:6]) <= 0:
        raise ArithmeticError(list(times))
    return dict(zip(TIMES, times), mismatches=counts[0], full_mismatches=counts[1],
                replayed=counts[2] if name == "certified_q20" else "")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("trunc8192"))
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("positive rounds required")
    manifest = Path("big/square8192.csv")
    with manifest.open() as f:
        cases = [r for r in csv.DictReader(f) if r["case"] in EXPECTED]
    if len(cases) != 2 or {r["case"]: r["sha256"] for r in cases} != EXPECTED:
        raise ValueError("unexpected frozen input manifest")
    args.output.mkdir(exist_ok=False)
    rng = random.Random(272312)
    dll = bind()
    files = [HERE / x for x in ("trunc.cu", "run.sh", "run.py", "trunc.so")]
    (args.output / "provenance.json").write_text(json.dumps(
        dict(inputs=EXPECTED, rounds=args.rounds, source={p.name:digest(p) for p in files},
             gpu_headers={p.name:digest(p) for p in Path("src/cuda").glob("*.cuh")}), indent=2))
    with (args.output / "rounds.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        for r in cases:
            path = prepare_one(r, Path("big"), None)
            data = upload(r, path, dll)
            try:
                gold = measure(dll, data, -1)
                if gold["mismatches"] or gold["full_mismatches"]:
                    raise ArithmeticError("frozen uniform failed")
                check(dll.trunc_init(data))
                stats = {method: [] for method in METHODS}
                for rep in range(args.rounds):
                    order = list(METHODS)
                    rng.shuffle(order)
                    for pos, name in enumerate(order):
                        row = run_one(dll, data, name)
                        writer.writerow(dict(case=r["case"], rep=rep, position=pos, method=name, **row))
                        f.flush()
                        if name != "uncertified_center" and (row["mismatches"] or row["full_mismatches"]):
                            raise ArithmeticError((r["case"], name, row))
                        stats[name].append(row)
                for name, rows in stats.items():
                    print(r["case"], name, "median ms", median(float(v["ms"]) for v in rows),
                          "replayed", rows[0].get("replayed"), "differences", rows[0]["full_mismatches"])
            finally:
                dll.trunc_release()
                dll.matched_close(data)


if __name__ == "__main__":
    main()
