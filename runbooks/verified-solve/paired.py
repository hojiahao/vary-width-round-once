"""Build, time and replay matched OpenBLAS/C-XSC and GPU-assisted solves."""
import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import shutil
import statistics
import struct
import subprocess
import tempfile
from pathlib import Path

import build
import directed
import poisson
import prepare
from check import read_csv, require

CASES = {"bcsstk10": 1086, "bcsstk24": 3562}
LARGE_HASH = "41bbb7044090c7f8ff071b7a21072750d4d1ce2f5b836dfcc5e8643842e5a6c5"
TIMES = [f"{engine}{suffix}_ms" for engine in ("cpu", "gpu") for suffix in ("", "_inverse", "_certificate")]
SUMMARY = ["case", "n", "workers", "rounds", *TIMES, "median_paired_speedup",
           "median_paired_certificate_speedup", "gpu_wins"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compile_pair(args):
    work = args.workdir.resolve()
    inputs = args.inputs.resolve()
    args.archive = inputs / "cxsc-2-5-4.tar.gz"
    small = inputs / "bcsstk10.tar.gz"
    large = inputs / "bcsstk24.mtx.gz"
    prepare.verify(args.archive, build.ARCHIVE_HASH)
    prepare.verify(small, prepare.SOURCE_HASH)
    prepare.verify(large, LARGE_HASH)
    prepare.prepare(None, work, source=small)
    with gzip.open(large, "rb") as data, (work / "bcsstk24.txt").open("wb") as matrix:
        shutil.copyfileobj(data, matrix)
    directed.compile_library(work, args.sm)
    build.build(args, paired=True)
    hashes = {name: digest(work / name) for name in
              ("bcsstk10.txt", "bcsstk24.txt", "paired", "libdirected.so",
               "vendor/scipy_openblas32/lib/libscipy_openblas.so")}
    (work / "files.json").write_text(json.dumps(hashes, indent=2) + "\n")


def topology():
    # Linux thread_siblings_list identifies all SMT siblings of a physical
    # core, even if a container's CPU affinity mask includes only a subset.
    cores = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
        cores.setdefault(path.read_text().strip(), []).append(cpu)
    quotas = []
    group = Path("/sys/fs/cgroup")
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        if line.startswith("0::"):
            relative = Path(line[3:].lstrip("/"))
            if ".." not in relative.parts and (group / relative).is_dir():
                group /= relative
    for parent in (group, *group.parents):
        path = parent / "cpu.max"
        if path.exists():
            limit, period = path.read_text().split()
            if limit != "max":
                quotas.append(int(limit) / int(period))
    for name in ("cpu", "cpu,cpuacct"):
        controller = Path("/sys/fs/cgroup") / name
        quota = controller / "cpu.cfs_quota_us"
        if quota.exists() and int(quota.read_text()) > 0:
            quotas.append(int(quota.read_text()) / int((controller / "cpu.cfs_period_us").read_text()))
    return cores, min(quotas, default=None)


def cases_for(root, metadata):
    # Existing archives have no generated matrix and keep both stiffness cases.
    if "generated_case" not in metadata:
        return CASES
    require(metadata["generated_case"] == poisson.CASE, "generated problem")
    prepare.verify(root / f"{poisson.CASE}.txt", poisson.SHA256)
    return {poisson.CASE: math.prod(poisson.GRID)}


def summarize(root, case, n, workers, rounds):
    rows = read_csv(root / f"{case}.csv")
    require(len(rows) == rounds + 1, case)
    for rep, row in enumerate(rows, -1):
        key = f"{case}-{rep}"
        require(int(row["n"]) == n and int(row["rep"]) == rep, key)
        require(row["first"] == ("gpu" if rep % 2 else "cpu"), key)
        require(int(row["omp_threads"]) == workers == int(row["blas_threads"]), key)
        require(row["gpu_plan"] in ("uniform", "group8", "group32", "joint"), key)
        require(int(row["inverse_differences"]) == int(row["certificate_differences"]) ==
                int(row["solution_differences"]) == 0, key)
        require(int(row["certificate_endpoints"]) == 2*n*n and int(row["solution_endpoints"]) == 2*n, key)
        for engine in ("cpu", "gpu"):
            total = float(row[f"{engine}_ms"])
            inverse = float(row[f"{engine}_inverse_ms"])
            certificate = float(row[f"{engine}_certificate_ms"])
            require(math.isfinite(total) and inverse > 0 and certificate > 0 and
                    inverse + certificate <= total, key)
        saved = (root / f"{key}.bin").read_bytes()
        require(len(saved) == 32*n, key)
        for offset in range(0, len(saved), 32):
            lo, hi = struct.unpack_from("<dd", saved, offset)
            require(math.isfinite(lo) and math.isfinite(hi) and lo <= hi and
                    saved[offset:offset+16] == saved[offset+16:offset+32], key)
        if case == poisson.CASE:
            poisson.check_residual(saved, poisson.GRID, paired=True)
    measured = rows[1:]
    medians = [statistics.median(float(r[k]) for r in measured) for k in TIMES]
    paired = [float(r["cpu_ms"]) / float(r["gpu_ms"]) for r in measured]
    cert = [float(r["cpu_certificate_ms"]) / float(r["gpu_certificate_ms"]) for r in measured]
    return [case, n, workers, rounds, *medians, statistics.median(paired),
            statistics.median(cert), sum(speedup > 1 for speedup in paired)]


def run(args):
    work = args.workdir.resolve()
    root = args.output.resolve()
    files = json.loads((work / "files.json").read_text())
    for name, expected in files.items():
        prepare.verify(work / name, expected)
    cores, quota = topology()
    # The pinned LP64 wheel has a build-time worker limit. Report it and
    # never label a quota-limited run as a full-machine result.
    max_workers = min(len(cores), max(1, int(quota)) if quota else len(cores), 64)
    workers = args.threads or max_workers
    require(1 <= workers <= max_workers, f"worker count, maximum {max_workers}")
    affinity = [cpus[0] for cpus in cores.values()][:workers]
    model = args.model.read_bytes()
    metadata = {"files": files, "model": hashlib.sha256(model).hexdigest(),
                "rounds": args.rounds, "allocated_by_core": cores, "cpu_quota": quota,
                "physical_cores": len(cores), "selected_cpus": affinity,
                "workers": workers, "all_allocated_cores": workers == len(cores),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "protocol.json"
    device = subprocess.check_output(["nvidia-smi", "--query-gpu=name,uuid,driver_version",
                                      "--format=csv"], text=True)
    metadata["devices"] = device.splitlines()
    if args.poisson8192:
        metadata["generated_case"] = poisson.CASE
    if manifest.exists():
        require(metadata == json.loads(manifest.read_text()), "rerun settings changed, use fresh output")
    else:
        if args.poisson8192:
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                matrix = Path(tmp) / f"{poisson.CASE}.txt"
                poisson.write_matrix(matrix, poisson.GRID)
                prepare.verify(matrix, poisson.SHA256)
                matrix.replace(root / matrix.name)
        with (root / "lscpu.txt").open("w") as log:
            subprocess.run(["lscpu"], stdout=log, check=True)
        (root / "model.txt").write_bytes(model)
        manifest.write_text(json.dumps(metadata, indent=2) + "\n")
    prepare.verify(root / "model.txt", metadata["model"])

    env = dict(os.environ, OMP_NUM_THREADS=str(workers), OPENBLAS_NUM_THREADS=str(workers),
               OMP_DYNAMIC="FALSE", OMP_PROC_BIND="FALSE", OPENBLAS_MAIN_FREE="1",
               OMP_WAIT_POLICY="PASSIVE", OZAKI_TIME_MODEL=str(root / "model.txt"))
    print(f"{workers} workers on {len(cores)} allocated physical cores, quota {quota}", flush=True)
    rows = []
    for case, n in cases_for(root, metadata).items():
        target = root / f"{case}.csv"
        matrix = (root if case == poisson.CASE else work) / f"{case}.txt"
        if not target.exists():
            print(f"Running {case}, {args.rounds} timed pairs", flush=True)
            pending = root / f"{case}.partial"
            with pending.open("w") as csv_log, (root / f"{case}.log").open("w") as stderr:
                subprocess.run(["taskset", "-c", ",".join(map(str, affinity)), work / "paired",
                                matrix, str(args.rounds), root / case],
                               check=True, env=env, stdout=csv_log, stderr=stderr)
            pending.replace(target)
        rows.append(summarize(root, case, n, workers, args.rounds))
    with (root / "summary.partial").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(SUMMARY)
        writer.writerows(rows)
    (root / "summary.partial").replace(root / "summary.csv")
    check_pair(root)


def check_pair(root):
    metadata = json.loads((root / "protocol.json").read_text())
    workers, rounds = metadata["workers"], metadata["rounds"]
    require(workers > 0 and rounds > 0, "protocol")
    cores = metadata["allocated_by_core"]
    require(metadata["physical_cores"] == len(cores) and
            metadata["all_allocated_cores"] == (workers == len(cores)), "CPU topology")
    require(len(metadata["selected_cpus"]) == workers and
            metadata["selected_cpus"] == [cpus[0] for cpus in cores.values()][:workers], "CPU placement")
    prepare.verify(root / "model.txt", metadata["model"])
    expected = read_csv(root / "summary.csv")
    cases = cases_for(root, metadata)
    require(len(expected) == len(cases), "summary")
    for (case, n), record in zip(cases.items(), expected):
        actual = summarize(root, case, n, workers, rounds)
        require(record == dict(zip(SUMMARY, map(str, actual))), case)
        print(case, "verified", rounds, "timed pairs, median CPU/GPU speedup",
              record["median_paired_speedup"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    compile_cmd = commands.add_parser("build")
    compile_cmd.add_argument("inputs", type=Path)
    compile_cmd.add_argument("workdir", type=Path)
    compile_cmd.add_argument("--sm", type=int, default=80)
    compile_cmd.add_argument("--jobs", type=int, default=4)
    execute = commands.add_parser("run")
    execute.add_argument("workdir", type=Path)
    execute.add_argument("output", type=Path)
    execute.add_argument("--model", type=Path, required=True)
    execute.add_argument("--rounds", type=int, default=4)
    execute.add_argument("--threads", type=int)
    execute.add_argument("--poisson8192", action="store_true",
                         help="run the 8192-unknown Poisson case in a separate output directory")
    commands.add_parser("check").add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "build":
        if args.jobs < 1:
            parser.error("positive jobs required")
        compile_pair(args)
    elif args.command == "run":
        if args.rounds < 1 or (args.threads is not None and args.threads < 1):
            parser.error("positive rounds and threads required")
        run(args)
    else:
        check_pair(args.output)


if __name__ == "__main__":
    main()
