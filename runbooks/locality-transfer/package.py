"""Assemble the SC27 scientific workload supplement from the checkout."""

import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED


ROOT = Path(__file__).resolve().parents[2]
RUNBOOK = Path("runbooks/locality-transfer")
NAME = "SC27-locality-transfer"
DEFAULT = ROOT.parent / "data/locality-transfer" / (NAME + ".zip")


def members():
    # Keep compiler outputs, device/process logs and raw Nsight databases local.
    paths = {
        Path("include/exact.hpp"),
        Path("src/cuda/gpu_methods.cuh"),
        Path("src/cuda/gpu_residue.cuh"),
        Path("src/cuda/gpu_wide.cuh"),
        Path("src/cuda/gpu_direct_crt.cuh"),
        Path("src/cuda/short_dot_selector.hpp"),
        Path("runbooks/eigenspectrum/certified_gpu.cu"),
        Path("runbooks/selector-transfer/planner_time.cuh"),
        Path("runbooks/selector-transfer/results/a100/calibration/model.txt"),
    }
    vendor = Path("runbooks/eigenspectrum/nearsum")
    paths.update(vendor / name for name in (
        "build.sh", "SHA256SUMS", "LICENSE.cuOzBLAS", "final-block-stride.patch",
        "ozblas-1.5a02.tgz", "nearsum_bridge.cu", "ozblas_adapter.hpp",
    ))
    paths.update(RUNBOOK / name for name in (
        "README.md", "audit.cpp", "package.py", "benchmark.py", "application.py",
        "workloads.py", "ecg.py", "layout.py", "summarize.py", "trace_gpu.py",
        "profile_summary.py", "filter_trial.py", "filter_summary.py",
        "gemmul/build.sh", "gemmul/check.cpp",
        "gemmul/bridge.cu", "gemmul/GEMMul8-3.5.7.tar.gz", "ozfp/README.md",
        "ozfp/__init__.py", "ozfp/scaling.py", "ozfp/upstream/LICENSE",
        "ozfp/upstream/kernel/g17_fp4mod2_dgemm/dgemm_ii.py",
        "ozfp/upstream/kernel/g20_int8_engine/dgemm_int8.py",
        "ozfp/upstream/kernel/g21_crt_light/crt_light.py",
        "results/measurements/metadata.json", "results/measurements/inputs.json",
        "results/measurements/layout.csv", "results/measurements/applications.csv",
        "results/measurements/timings.csv", "results/summary.csv",
        "results/oldtrace.csv", "results/filteredtrace.csv",
        "results/filter-study/paired.csv", "results/filter-study/meta.json",
        "results/filter-study/summary.csv",
    ))

    for path in sorted(paths):
        source = ROOT / path
        if source.resolve(strict=True) != source or not source.is_file():
            raise ValueError(f"Expected a regular file at {path}")
        yield path.as_posix(), source.read_bytes()


def build(destination):
    payload = dict(members())
    payload["README.md"] = (
        "# SC27 scientific workload supplement\n\n"
        "Run `sha256sum -c SHA256SUMS` in this directory. "
        "Follow the [reproduction guide](runbooks/locality-transfer/README.md) "
        "from this directory to verify the recorded results or rerun the GPU study.\n"
    ).encode()
    payload["SHA256SUMS"] = "".join(
        f"{sha256(data).hexdigest()}  {name}\n" for name, data in sorted(payload.items())
    ).encode()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        archive = Path(tmp) / destination.name
        with ZipFile(archive, "w") as bundle:
            for name, data in sorted(payload.items()):
                info = ZipInfo(f"{NAME}/{name}")  # Fixed timestamp, no build paths.
                info.create_system = 3
                info.external_attr = (0o100755 if name.endswith(".sh") else 0o100644) << 16
                bundle.writestr(info, data, compress_type=ZIP_DEFLATED)
        with ZipFile(archive) as bundle:
            for name, data in payload.items():
                if bundle.read(f"{NAME}/{name}") != data:
                    raise ValueError(f"Archive verification failed at {name}")
        digest = sha256(archive.read_bytes()).hexdigest()
        checksum = archive.with_suffix(".zip.sha256")
        checksum.write_text(f"{digest}  {archive.name}\n")
        archive.replace(destination)
        checksum.replace(destination.with_suffix(".zip.sha256"))
    print(f"{destination} ({len(payload)} files)\nSHA-256 {digest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    args = parser.parse_args()
    if args.output.suffix != ".zip":
        parser.error("choose a .zip output path")
    build(args.output)
