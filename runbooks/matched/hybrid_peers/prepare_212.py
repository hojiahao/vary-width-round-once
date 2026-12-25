"""Assemble a relocatable A100 trial from the code and the archived raw assets."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
MATCHED = HERE.parent
REPO = MATCHED.parents[1]
sys.path.insert(0, str(HERE))
from audit import check_suite


def copy_files(source, dest, names):
    dest.mkdir(parents=True, exist_ok=True)
    for name in names:
        shutil.copyfile(source / name, dest / name)


def prepare(dest, assets):
    code = assets / "code"
    results = assets / "data/experiments/results"
    archive = results / "sc27-runpod-20261223/source"
    timings = code / "experiments/results/timings/sc27-runpod-20261223"
    cases = []
    for size in (51, 60, 56, 32, 7, 6):
        log = json.loads((timings / f"joint{size}/provenance.json").read_text())
        if len(log["cases"]) != size:
            raise ValueError(f"incorrect size of archived joint{size}")
        cases.extend(log["cases"])
    check_suite(cases)
    with (dest / "manifest.csv").open("w", newline="") as f:
        fields = ("case", "m", "n", "k", "split", "distribution", "seed", "references",
                  "representation", "pair", "sha256")
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(cases, key=lambda c: c["case"]))

    combo = dest / "combo"
    subprocess.run([sys.executable, "-IB", MATCHED / "layout_trial/prepare.py",
                    combo, "--gpu-only"], check=True)
    copy_files(REPO / "src/cuda", combo, ["gpu_recovery.hpp", "gpu_truncated.cuh", "gpu_repeated.cuh"])
    copy_files(REPO / "runbooks/selector-transfer", combo,
               ["planner_dp.hpp", "planner_time.cuh", "profile.cu", "fit_profile.py"])
    copy_files(MATCHED, combo, ["eft_tiled.cu", "eft_tiled.py", "eft_gram.cu", "eft_gram.py",
                                "selector_trial.py", "selector_real.py", "selector_unseen.py",
                                "matched-inputs.csv"])
    copy_files(MATCHED / "hybrid_trial", combo, ["hybrid.py", "hybrid.cu", "hybrid_inputs.py"])
    copy_files(MATCHED / "hybrid_gate", combo, ["new_inputs.py"])
    copy_files(REPO / "benchmarks", combo, ["cases.hpp", "generate_rect.cpp"])
    copy_files(REPO / "include", combo, ["exact.hpp"])
    copy_files(HERE, dest / "hybrid_peers", ["run.py", "all.cu", "build.sh", "audit.py", "inputs_212.py"])
    shutil.copyfile(HERE / "launch.sh", dest / "launch.sh")

    # The archived wrappers depend on the same paired and selector modules
    # already imported by run.py. Only the external entry points are linked.
    copy_files(archive / "peerpack", dest / "peerpack",
               ["peer.cu", "run.py", "upstream.sha256"])
    copy_files(archive / "vendorpack", dest / "vendorpack", ["vendor.cu", "run.py"])
    copy_files(REPO / "runbooks/eigenspectrum/nearsum", dest / "peerpack",
               ["ozblas-1.5a02.tgz", "ozblas_adapter.hpp", "final-block-stride.patch", "LICENSE.cuOzBLAS"])
    copy_files(code / "runbooks/locality-transfer/gemmul", dest / "peerpack", ["GEMMul8-3.5.7.tar.gz"])
    copy_files(code / "data/inputs/uci-multiple-features", dest / "raw", ["uci-mfeat-full.zip"])
    copy_files(code / "data/inputs/scientific-matrices/raw", dest / "raw", ["tecator.dat"])
    copy_files(code / "runbooks/locality-transfer", dest / "science", ["ecg.py", "workloads.py"])
    copy_files(archive / "science", dest / "science", ["ecg.dat", "gen_science.py"])
    copy_files(results / "sc27-a100-20261222/source", dest / "science", ["quakes.csv"])

    records = {name.removeprefix("./"): sha for sha, name in
               (line.split("  ", 1) for line in (archive / "remote.sha256").read_text().splitlines())}
    for key in ("peerpack/peer.cu", "peerpack/run.py", "vendorpack/vendor.cu",
                "vendorpack/run.py", "science/ecg.py", "science/workloads.py", "science/gen_science.py"):
        if hashlib.sha256((dest / key).read_bytes()).hexdigest() != records[key]:
            raise ValueError(f"modified archived source {key}")
    # Vector math changed the four Fiji digests on a recent NumPy build.
    # Use scalar libm for the same pointwise functions and require every
    # operand and reference byte to match the original EPYC run.
    workloads = dest / "science/workloads.py"
    source = workloads.read_text().replace("import argparse", "import argparse\nimport math")
    for function in ("cos", "sin", "exp"):
        source = source.replace(f"np.{function}(", f"np.vectorize(math.{function}, otypes=[float])(")
    workloads.write_text(source)
    subprocess.run(["sha256sum", "--strict", "-c", "upstream.sha256"], cwd=dest / "peerpack", check=True)
    paths = sorted(p for p in dest.rglob("*") if p.is_file())
    with (dest / "sources.sha256").open("x") as f:
        for path in paths:
            print(hashlib.sha256(path.read_bytes()).hexdigest(), path.relative_to(dest), sep="  ", file=f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workdir", type=Path)
    parser.add_argument("assets", type=Path)
    args = parser.parse_args()
    target = args.workdir.resolve()
    if target.exists():
        parser.error("choose a new working directory")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temp:
        stage = Path(temp) / "stage"
        stage.mkdir()
        prepare(stage, args.assets.resolve())
        stage.rename(target)
    print(f"Prepared 212 inputs and source digests in {target}")
