"""Repeat C-XSC complete solves and independent certificate replay."""
import argparse
import csv
import gzip
import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

from check import HEADER, summarize


def run(args):
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    with (output / "cpu.log").open("w") as log:
        subprocess.run(["lscpu"], stdout=log, check=True)
        print(platform.platform(), file=log)
        print("allocated CPUs", sorted(os.sched_getaffinity(0)), file=log)
    with (output / "inputs.sha256").open("w") as hashes:
        for path in (args.small, args.large, args.capture.with_suffix(".operands"),
                     args.capture.with_suffix(".endpoints")):
            print(hashlib.sha256(path.read_bytes()).hexdigest(), " " + path.name, file=hashes)

    def timed(stem, threads, command):
        env = dict(os.environ, OMP_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS=str(threads),
                   OMP_DYNAMIC="FALSE", OMP_WAIT_POLICY="PASSIVE")
        with (output / (stem + ".csv")).open("x") as csv_file, \
             (output / (stem + ".log")).open("x") as log:
            subprocess.run([args.binary.resolve(), *command], check=True, env=env,
                           stdout=csv_file, stderr=log)

    for threads in args.threads:
        timed(f"replay-{threads}", threads, ["--replay", args.capture])

    with tempfile.TemporaryDirectory() as tmp, (output / "summary.csv").open("x") as summary:
        large = Path(tmp) / "bcsstk24.mtx"
        with gzip.open(args.large, "rb") as source, large.open("wb") as dest:
            shutil.copyfileobj(source, dest)
        for case, matrix in [("bcsstk10", args.small), ("bcsstk24", large)]:
            for threads in args.threads:
                prefix = f"{case}-{threads}"
                timed(prefix, threads, [matrix, str(args.rounds), output / prefix])
        report = csv.writer(summary)
        report.writerow(HEADER)
        report.writerows(summarize(output, args.threads, args.rounds))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("small", type=Path, help="BCSSTK10, dense text")
    parser.add_argument("large", type=Path, help="BCSSTK24, compressed Matrix Market")
    parser.add_argument("capture", type=Path, help="BCSSTK10 operand/endpoint stem")
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, nargs="+", required=True)
    parser.add_argument("--rounds", type=int, default=3)
    options = parser.parse_args()
    if options.rounds < 1 or min(options.threads) < 1:
        parser.error("positive rounds and thread counts required")
    run(options)
