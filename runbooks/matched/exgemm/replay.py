"""Diagnose the final rounding in the pinned SC27 ExGEMM port on the CPU.

Use the SC27 data/experiments/results/sc27-runpod-20261223 archive as
--archive. Optional --stage produces a separate, visibly modified A100 port.
The original source and its measurements are never edited.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent
MANIFEST = "adcfbee51809407a0bb376478f77ac64e7f57bc9118e0eedc73a825fa42605f3"


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stage(port, destination, cases):
    """Build a fresh local port with only the OpenCL finalizer changed."""
    if destination.exists():
        raise FileExistsError(destination)
    shutil.copytree(port, destination)
    original = destination / "upstream.sha256"
    original.rename(destination / "unmodified.sha256")
    replacement = (HERE / "round.cl").read_text()
    for path in sorted((destination / "upstream").glob("ExGEMM.*.cl")):
        text = path.read_text()
        start = text.index("double Round(long *accumulator)")
        end = text.index("\n}", start) + 2
        path.write_text(text[:start] + replacement + text[end:])
    with original.open("w") as stream:
        for path in sorted((destination / "upstream").iterdir()):
            stream.write(f"{checksum(path)}  upstream/{path.name}\n")
    with (destination / "square1024.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(cases[0]))
        writer.writeheader()
        writer.writerows(cases)
    # Keep the modified port distinguishable in every generated run record.
    runner = destination / "run.py"
    contents = runner.read_text().replace("info = dict(", 'info = dict(port="local-round-to-even", ')
    if "local-round-to-even" not in contents:
        raise ValueError("unexpected runner version")
    runner.write_text(contents)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--generator", required=True, type=Path)
    parser.add_argument("--stage", type=Path, help="prepare modified port and retain its inputs")
    args = parser.parse_args()
    port = args.archive / "source/expack"
    if checksum(port / "upstream.sha256") != MANIFEST:
        raise ValueError("unexpected ExGEMM source manifest")
    subprocess.run(["sha256sum", "--quiet", "-c", "upstream.sha256"], cwd=port, check=True)
    provenance = json.loads((args.archive / "xs1024/provenance.json").read_text())
    cases = provenance["cases"]
    if len(cases) != 3 or any("relaxed" in s for s in provenance["options"].values()):
        raise ValueError("need the three original strict cases")
    with (args.archive / "xs1024/summary.csv").open() as stream:
        expected = {r["case"]: int(r["max_mismatches"])
                    for r in csv.DictReader(stream) if r["method"] == "superacc"}
    with tempfile.TemporaryDirectory() as temp:
        build = Path(temp)
        source = (port / "upstream/ExGEMM.Superacc.cl").read_text()
        scalar = source[:source.index("__kernel void gemm(")]
        scalar = scalar.replace("double Round(", "double UpstreamRound(")
        (build / "opencl_scalar.hpp").write_text(scalar)
        binary = build / "replay"
        subprocess.run(["g++", "-std=c++17", "-O2", "-fwrapv", "-ffp-contract=off",
                        "-I", build, HERE / "replay.cpp", "-o", binary], check=True)
        print("case,witnesses,original_mismatches,modified_mismatches")
        for row in cases:
            path = build / (row["case"] + ".bin")
            subprocess.run([args.generator.resolve(), path, row["distribution"], row["m"],
                            row["n"], row["k"], row["seed"], row["references"]], check=True)
            if checksum(path) != row["sha256"]:
                raise ValueError(f"input hash mismatch for {row['case']}")
            result = subprocess.check_output([binary, path], text=True).strip()
            print(f"{row['case']},{result}")
            if result != f"{row['references']},{expected[row['case']]},0":
                raise ArithmeticError("CPU witness counts differ from the registered diagnosis")
            if not args.stage:
                path.unlink()
        if args.stage:
            stage(port, args.stage, cases)
            for path in build.glob("*.bin"):
                shutil.move(path, args.stage / path.name)


if __name__ == "__main__":
    main()
