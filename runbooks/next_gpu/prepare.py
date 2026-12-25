"""Assemble portable execution bundles from a checkout and the SC27 data archive."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROFILE = ("a100", "b300", "dual")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage(name, root, assets, wheels):
    def include(folder, *patterns):
        for pattern in patterns:
            files = list((ROOT / folder).glob(pattern))
            if not files:
                raise FileNotFoundError(f"missing {folder}/{pattern}")
            for file in files:
                dest = root / file.relative_to(ROOT)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(file, dest)

    root.mkdir()
    (root / "profile").write_text(name + "\n")
    shutil.copyfile(HERE / "run.sh", root / "run.sh")
    include("src/cuda", "*.cuh", "*.hpp")
    include("include", "exact.hpp")
    selector = "runbooks/selector-transfer"
    include(selector, "planner_dp.hpp", "planner_time.cuh", "fit_profile.py", "profile.cu")
    if name != "b300":
        include("runbooks/multi-gpu", "*.cu", "*.cpp", "*.hpp", "*.py", "*.csv", "*.sh")
    if name != "dual" or assets:
        include("runbooks/matched", "paired.cu", "paired.py", "selector_trial.py",
                "run_matched.py", "matched-inputs.csv")
    if name == "dual" and assets:
        include(selector, "product_gate.cu")
        include("runbooks/matched/hybrid_peers", "audit.py")
        include("runbooks/next_gpu", "recheck.py")
        trial = assets / "data/experiments/results/sc27-a100-matched-20261225/results"
        shutil.copyfile(trial / "calibration/model.txt", root / "a100-model.txt")
    if name == "b300":
        include("benchmarks", "generate_rect.cpp", "cases.hpp")
        include(selector, "dispatch.py", "dispatch.cu")
    if name == "a100":
        include("runbooks/verified-solve", "*.py", "*.cu", "*.cuh", "*.cpp", "*.hpp")
        include("runbooks/matched", "truncation/run.py")
        include(selector, "product_gate.py", "product_gate.cu", "guarded_repeat.py")
        include("src", "matmul.cpp")
        include("tests", "test_gpu_product.cu")
        include("include", "reference_gemm.hpp", "matmul.hpp", "residue.hpp")
        inputs = root / "solver-inputs"
        inputs.mkdir()
        sources = assets / "extra/legacy-inputs/vendor-download"
        large = assets / "data/experiments/results/sc27-independent-large-20261223/inputs"
        wheel, = wheels.glob("scipy_openblas32-0.3.30.0.8-*x86_64.whl")
        if digest(wheel) != "b3e980185ab7d959c75c7f0f49b15209ec85434a09144f6cbfe3a45fa825b436":
            raise ValueError("unexpected OpenBLAS wheel")
        for src in (sources / "cxsc-2-5-4.tar.gz", sources / "bcsstk10.tar.gz",
                    large / "bcsstk24.mtx.gz", wheel):
            shutil.copyfile(src, inputs / src.name)
        subprocess.run([sys.executable, "-IB", ROOT / "runbooks/matched/hybrid_peers/prepare_212.py",
                        root / "peers", assets], check=True)
    files = sorted(p for p in root.rglob("*") if p.is_file())
    with (root / "sources.sha256").open("x") as out:
        for file in files:
            print(digest(file), file.relative_to(root), sep="  ", file=out)
    subprocess.run(["bash", "run.sh", "check"], cwd=root, check=True)


def package(args):
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output) as tmp:
        archives = []
        for name in args.profiles:
            root = Path(tmp) / ("sc27-" + name)
            stage(name, root, args.assets, args.wheels)
            archive = root.with_suffix(".tar.gz")
            with tarfile.open(archive, "w:gz", compresslevel=3) as bundle:
                bundle.add(root, arcname=root.name)
            archives.append(archive)
        for archive in archives:
            record = archive.with_suffix(".gz.sha256")
            record.write_text(f"{digest(archive)}  {archive.name}\n")
            archive.replace(args.output / archive.name)
            record.replace(args.output / record.name)
            print(args.output / archive.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--profiles", choices=PROFILE, nargs="+", default=PROFILE)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--wheels", type=Path)
    options = parser.parse_args()
    if "a100" in options.profiles and not (options.assets and options.wheels):
        parser.error("the A100 bundle needs --assets and --wheels")
    package(options)
