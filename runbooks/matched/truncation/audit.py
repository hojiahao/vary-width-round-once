"""Check completeness and summarize paired q20 timings from the resident probe."""
import argparse
import csv
from fractions import Fraction
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median


def check_archive(folder, meta):
    archive = folder.parent
    probe = Path(__file__).resolve().parent
    cuda = archive / "source/sc/src/cuda"
    for name in ("trunc.cu", "run.py", "run.sh"):
        if sha256((probe / name).read_bytes()).hexdigest() != meta["source"][name]:
            raise ValueError(f"unexpected source hash: {name}")
    for name, digest in meta["gpu_headers"].items():
        if sha256((cuda / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"unexpected header hash: {name}")
    with (archive / "big/square8192.csv").open() as f:
        manifest = [r for r in csv.DictReader(f) if r["distribution"] in ("plain", "rowscaled")]
    if len(manifest) != 2 or {r["case"]:r["sha256"] for r in manifest} != meta["inputs"]:
        raise ValueError("input manifest differs from recorded hashes")
    for r in manifest:
        if [int(r[key]) for key in ("m", "n", "k", "seed", "references")] != [8192]*3+[272312, 1024]:
            raise ValueError("unexpected input dimensions or references")
    primes = [p for p in range(251, 1, -1)
              if all(p % d for d in range(2, math.isqrt(p)+1))]
    product = math.prod(primes[:20])
    upper = float.fromhex("0x1.c77e21f5b6121p-31")
    if not (2*8192*(2**69-1)**2 < product and 8192*125**2 < 2**31
            and Fraction(upper) >= Fraction(2**122, product)):
        raise ArithmeticError("invalid fixed-channel bound")
    print("source hashes, archived CUDA headers, input manifest and q20 constants verified")
    print("P20", product, "rounds.csv SHA256", sha256((folder / "rounds.csv").read_bytes()).hexdigest())


def audit(folder, archive=False):
    with (folder / "provenance.json").open() as f:
        meta = json.load(f)
    with (folder / "rounds.csv").open() as f:
        rows = list(csv.DictReader(f))
    if archive:
        check_archive(folder, meta)
    methods = ("global", "auto_hist", "uncertified_center", "certified_q20")
    cases = meta["inputs"]
    k = meta["rounds"]
    index = {(r["case"], int(r["rep"]), r["method"]): r for r in rows}
    keys = {(c,i,m) for c in cases for i in range(k) for m in methods}
    if len(index) != len(rows) or set(index) != keys:
        raise ValueError("missing or duplicate measurement")
    for r in rows:
        for key, value in r.items():
            if key.endswith("ms") and value and not (math.isfinite(float(value)) and float(value)>=0):
                raise ValueError((key, value))
        if r["method"] != "uncertified_center" and (int(r["mismatches"]) or int(r["full_mismatches"])):
            raise ArithmeticError(r)
    for case in cases:
        sample = {m:[index[case, i, m] for i in range(k)] for m in methods}
        for i in range(k):
            if {int(sample[m][i]["position"]) for m in methods} != set(range(len(methods))):
                raise ValueError(f"non-permutation in {case} round {i}")
        cert = sample["certified_q20"]
        control = sample["uncertified_center"]
        replay = {int(r["replayed"]) for r in cert}
        if len(replay) != 1 or not 0 <= min(replay) <= 8192**2:
            raise ValueError("unstable repair count")
        errors = {int(r["full_mismatches"]) for r in control}
        if len(errors) != 1 or max(errors)>min(replay):
            raise ValueError("unexpected center mismatch count")
        print(case, "rounds", k, "replay", min(replay), "certified percent",
              round(100*(1-min(replay)/8192**2), 6), "center errors", min(errors))
        for method in methods:
            values = sample[method]
            times = {key:round(median(float(r[key]) for r in values),6)
                     for key in values[0] if key.endswith("ms") and values[0][key]}
            print(method, times)
        for key in ("truncate_ms","crt_queue_ms","ms"):
            diff = [float(a[key])-float(b[key]) for a,b in zip(cert,control)]
            print("paired certified minus center", key, round(median(diff), 6))
        print("first pass event median ms", round(median(
            sum(float(r[key]) for key in ("scan_ms","truncate_ms","pack_ms","gemm_ms","crt_queue_ms"))
            for r in cert), 6))
        for method in ("auto_hist", "global"):
            ratios = [float(b["ms"])/float(a["ms"]) for a,b in zip(cert,sample[method])]
            print(method, "over certified median", round(median(ratios), 6),
                  "certified wins", sum(x>1 for x in ratios))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--archive", action="store_true", help="also check the archived source and input manifest")
    args = parser.parse_args()
    audit(args.folder, args.archive)
