"""Verify and summarize the same-device EmuGEMM comparison from two archives."""
from argparse import ArgumentParser
import csv
import hashlib
import json
import math
from pathlib import Path
from random import Random
from statistics import median


METHODS = ("global", "auto_hist", "torch_dgemm", "emu_ii_8", "emu_ii_12", "emu_ii_15")
ORDERS = (1024, 2048, 4096)


def digests(path):
    pairs = (line.split("  ", 1) for line in path.read_text().splitlines())
    return {name: digest for digest, name in pairs}


def verify(archive, prior):
    source = Path(__file__).with_name("emu_peer.py")
    runner = hashlib.sha256(source.read_bytes()).hexdigest()
    binaries = digests(archive / "binaries.sha256")
    if binaries["emu.zip"] != "45d0aa51c5a35f16f9f5f697d68ec4873a5469973d3f7bbe51bb1b7cfa6bbb42":
        raise ValueError("expected the EmuGEMM A1 archive")
    inputs = digests(archive / "inputs.sha256")
    for n in ORDERS:
        folder = archive / "emu-results" / str(n)
        info = json.loads((folder / "provenance.json").read_text())
        if (info["rounds"], info["seed"], info["channels"]) != (11, 47219, [8, 12, 15]):
            raise ValueError(f"unexpected protocol in {folder}")
        if info["script"] != runner or info["build"]["sha256"] != binaries["ref.so"]:
            raise ValueError(f"unexpected comparator build in {folder}")
        with (prior / "big" / f"square{n}.csv").open() as stream:
            cases = list(csv.DictReader(stream))
        rng = Random(info["seed"])
        rng.shuffle(cases)
        if info["cases"] != cases or len(cases) != 3:
            raise ValueError(f"unexpected input order in {folder}")
        with (folder / "rounds.csv").open() as stream:
            rows = csv.DictReader(stream)
            for case in cases:
                name = case["case"]
                if inputs[f"inputs/{name}.bin"] != case["sha256"]:
                    raise ValueError(f"unexpected input digest for {name}")
                times = {m: [] for m in METHODS}
                errors = {}
                for rep in range(info["rounds"]):
                    order = list(METHODS)
                    rng.shuffle(order)
                    for pos, method in enumerate(order):
                        row = next(rows, None)
                        if not row or (row["case"], int(row["rep"]), int(row["position"]),
                                       row["method"]) != (name, rep, pos, method):
                            raise ValueError(f"bad launch sequence in {folder}")
                        ms = float(row["ms"])
                        counts = int(row["mismatches"]), int(row["full_mismatches"])
                        if (int(row["checked"]) != 1024 or int(row["full_checked"]) != n*n
                                or not 0 < ms < math.inf or not 0 <= counts[0] <= 1024
                                or not 0 <= counts[1] <= n*n):
                            raise ValueError(f"invalid measurement for {name} and {method}")
                        if errors.setdefault(method, counts) != counts:
                            raise ValueError(f"bit counts changed across rounds for {name} and {method}")
                        if method in ("global", "auto_hist") and any(counts):
                            raise ValueError(f"reference mismatch for {name} and {method}")
                        times[method].append(ms)
                for method in METHODS:
                    yield n, method, median(times[method]), *errors[method]
            if next(rows, None):
                raise ValueError(f"extra launch in {folder}")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("prior", type=Path, help="sc27-runpod-20261223")
    parser.add_argument("archive", type=Path, help="device-specific *-emugemm-20261225 directory")
    args = parser.parse_args()
    records = list(verify(args.archive, args.prior))
    print("order,method,inputs,sum_median_ms,sample_diffs,samples,full_diffs,outputs")
    for size in (*ORDERS, "all"):
        for method in METHODS:
            group = [r for r in records if r[1] == method and size in ("all", r[0])]
            print(size, method, len(group), f"{sum(r[2] for r in group):.6f}",
                  sum(r[3] for r in group), 1024 * len(group),
                  sum(r[4] for r in group), sum(r[0]**2 for r in group), sep=",")


if __name__ == "__main__":
    main()
