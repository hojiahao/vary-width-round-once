"""Run from sc/ with the hybrid sources in combo/ and both frozen peer packs."""
import argparse
import csv
import ctypes as C
import importlib.util
import json
import os
from pathlib import Path
import random
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
HYBRID = Path.cwd()/"combo"
sys.path[:0] = [str(HYBRID), str(HERE)]
from hybrid import SEED, check, digest, identity, load, measure, prepare_one, run, upload, write_csv
from paired import POLICY


def module(pack):
    spec = importlib.util.spec_from_file_location(pack, Path.cwd()/pack/"run.py")
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    return reader


PEERS = module("peerpack")
VENDOR = module("vendorpack")
INTERNAL = ("global", "group32", "layout", "hybrid")
FIELDS = ("case", "m", "n", "k", "rep", "position", "method", "checked", "full_checked",
          "ms", "stream_ms", "selected", "mismatches", "full_mismatches", "external_work_bytes",
          "differences_from_native", "identity_check", "replayed")


def configure(dll, joint=False):
    ptr, ui, si, fp = C.c_void_p, C.POINTER(C.c_uint), C.POINTER(C.c_int), C.POINTER(C.c_double)
    dll.peer_release.restype = dll.vendor_release.restype = None
    dll.peer_count.restype = C.c_int
    if dll.peer_count() != len(PEERS.EXTERNAL):
        raise RuntimeError("missing NearSum")
    signatures = {"hybrid_run": [ptr, C.c_int, fp, ui],
                  "peer_run": [ptr, C.c_int, fp, ui, C.POINTER(C.c_ulonglong)],
                  "vendor_configure": [C.c_int, si], "vendor_reference": [ptr],
                  "vendor_run": [ptr, C.c_int, fp, ui, C.c_char_p]}
    for name, types in signatures.items():
        fn = getattr(dll, name)
        fn.argtypes, fn.restype = types, C.c_char_p
    config = {}
    modes = []
    for i, name in enumerate(VENDOR.EXTERNAL):
        settings = (C.c_int*6)()
        error = dll.vendor_configure(i, settings)
        if error:
            if i == 0:
                check(error)
            config[name] = dict(unsupported=error.decode())
        else:
            keys = ("cublas_version", "math", "strategy", "control", "mantissa_max", "offset")
            config[name] = dict(zip(keys, settings))
            modes.append(name)
    print("cuBLAS", config, flush=True)
    internal = INTERNAL
    if joint:
        if tuple(modes) != VENDOR.EXTERNAL:
            raise RuntimeError("212-input protocol requires all four cuBLAS modes")
        dll.joint_policy.argtypes = []
        dll.joint_policy.restype = C.c_int
        dll.joint_id = dll.joint_policy()
        if dll.joint_id < 0 or POLICY.get(dll.joint_id, "auto-joint") != "auto-joint":
            raise RuntimeError("invalid joint policy id")
        POLICY[dll.joint_id] = "auto-joint"
        internal += ("auto-joint",)
    return internal + PEERS.EXTERNAL + tuple(modes), config


def trial(dll, case, inputs, methods, rounds, rng, writer, stream):
    split = inputs/case["split"]
    path = prepare_one(case, split if split.is_dir() else inputs, None)
    reason = identity(path, case)
    m, n, k = (int(case[f]) for f in ("m", "n", "k"))
    samples = {name: [] for name in methods}
    data = upload(case, path, dll)
    try:
        ref = measure(dll, data, -1)
        if ref["mismatches"] or ref["full_mismatches"]:
            raise ArithmeticError(f"bad reference {path}")
        check(dll.vendor_reference(data))
        for rep in range(rounds):
            order = list(methods)
            rng.shuffle(order)
            for pos, method in enumerate(order):
                if method == "auto-joint":
                    timing = measure(dll, data, dll.joint_id)
                    row = {key: timing[key] for key in ("ms", "selected", "mismatches", "full_mismatches")}
                elif method in INTERNAL:
                    row = run(dll, data, method)
                elif method in PEERS.EXTERNAL:
                    row = PEERS.peer(dll, data, method)
                else:
                    row = VENDOR.peer(dll, data, method, None)
                writer.writerow(dict(case=case["case"], m=m, n=n, k=k, rep=rep, position=pos,
                                     method=method, checked=case["references"], full_checked=m*n, **row))
                stream.flush()
                if method in (*INTERNAL, "auto-joint") and (row["mismatches"] or row["full_mismatches"]):
                    raise ArithmeticError(f"{method} mismatch on {path}")
                if method == "hybrid":
                    checked = row["identity_check"]
                    if ((checked and (reason == 1 or checked != (1 if reason == 0 else 2)))
                            or (row["selected"] == "gram") != (checked == 1)):
                        raise ArithmeticError("invalid Gram dispatch")
                samples[method].append(row)
    finally:
        dll.matched_close(data)
    for method, rows in samples.items():
        paths = {r["selected"] for r in rows}
        if len(paths) != 1:
            raise ArithmeticError("non-deterministic dispatch")
        worst = max(r["full_mismatches"] for r in rows)
        witness = max(r["mismatches"] for r in rows)
        yield dict(case=case["case"], method=method, rounds=len(rows),
                   median_ms=median(float(r["ms"]) for r in rows),
                   max_mismatches=witness, max_full_mismatches=worst,
                   eligible=int(not (worst or witness)), selected=paths.pop())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "manifest", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--lib", type=Path, default=HERE/"all.so")
    parser.add_argument("--rounds", type=int, default=11)
    parser.add_argument("--auto-joint", action="store_true", help="include the calibrated six-device planner")
    args = parser.parse_args()
    with args.manifest.open(newline="") as f:
        cases = list(csv.DictReader(f))
    if not cases or len({c["case"] for c in cases}) != len(cases) or args.rounds < 1:
        parser.error("expected unique cases and positive rounds")
    if any(k.startswith(("CUBLAS_EMULAT", "CUBLAS_FIXEDPOINT_EMULATION")) for k in os.environ):
        parser.error("unset cuBLAS emulation overrides")
    if args.auto_joint:
        from audit import check_suite
        check_suite(cases)
        if args.rounds != 11:
            parser.error("expected 11 rounds for the 212-input comparison")
        model = Path(os.environ["OZAKI_TIME_MODEL"])
        model_digest = digest(model)
    dll = load(args.lib)
    if (dll.config["barrett"], dll.config["channels"]) != (1, 4):
        raise RuntimeError("unexpected packing build")
    methods, config = configure(dll, args.auto_joint)
    rng = random.Random(SEED)
    rng.shuffle(cases)
    args.output.mkdir(parents=True, exist_ok=False)
    files = [HERE/name for name in ("all.cu", "vendor.inc", "peer.inc", "run.py", "build.sh")]
    files += [Path(p)/"run.py" for p in ("peerpack", "vendorpack")]
    files += [Path(p) for p in ("peerpack/gem/lib/libgemmul8.a", "peerpack/ozblas-1.5a02/lib/libcuozblas.a",
                                "peerpack/ozblas_adapter.hpp", "peerpack/upstream.sha256")]
    files += [p for p in HYBRID.iterdir() if p.suffix in {".py", ".cu", ".cuh", ".hpp"}]
    info = dict(config=config, seed=SEED, methods=methods, cases=cases, rounds=args.rounds, build=dll.config,
                manifest_sha256=digest(args.manifest),
                sources={p.parent.name+"/"+p.name: digest(p) for p in sorted(files)},
                comparison="One warmed call per timed call, host wall time; per-case eligibility requires all rounds.")
    if args.auto_joint:
        info["model_sha256"] = model_digest
    (args.output/"provenance.json").write_text(json.dumps(info, indent=2))
    partial = args.output/"rounds.inprogress.csv"
    summary = []
    try:
        with partial.open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            for i, case in enumerate(cases, 1):
                result = list(trial(dll, case, args.inputs, methods, args.rounds, rng, writer, stream))
                summary.extend(result)
                print(i, case["case"], [(r["method"], round(r["median_ms"], 5), r["max_full_mismatches"])
                                         for r in result], flush=True)
    finally:
        dll.peer_release()
        dll.vendor_release()
    if args.auto_joint and digest(model) != model_digest:
        raise ValueError("calibration changed during measurement")
    write_csv(args.output/"summary.csv", summary)
    partial.rename(args.output/"rounds.csv")


if __name__ == "__main__":
    main()
