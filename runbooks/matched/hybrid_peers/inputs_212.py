"""Regenerate the six suites. --check discards the matrix files after validation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
COMBO = ROOT / "combo"
sys.path[:0] = [str(HERE), str(COMBO)]
from audit import check_suite, read
from run_matched import prepare_one, read_manifest
import hybrid_inputs
import selector_unseen


def generate(out, check):
    workers = 1 if check else int(os.environ.get("PEER212_INPUT_JOBS", "4"))
    if workers < 1:
        raise ValueError("PEER212_INPUT_JOBS must be positive")
    expected = read(ROOT / "manifest.csv")
    check_suite(expected)
    seen = set()
    fields = ("case", "m", "n", "k", "references", "sha256")
    originals = {r["case"]: r for r in expected}

    def collect(folder):
        for row in read(folder / "manifest.csv"):
            name = row["case"]
            if name in seen or any(row[k] != originals[name][k] for k in fields):
                raise ValueError(f"input differs from original run: {name}")
            seen.add(name)
            path = folder / (name + ".bin")
            if not check:
                prepare_one(row, folder, None).rename(out / path.name)
            elif path.exists():
                prepare_one(row, folder, None).unlink()

    with TemporaryDirectory(dir=out) as scratch:
        tmp = Path(scratch)
        generator = tmp / "generate_rect"
        subprocess.run(["g++", "-std=c++17", "-O2", COMBO / "generate_rect.cpp", "-o", generator],
                       check=True)
        def original(row):
            path = prepare_one(originals[row["case"]], out, generator)
            if check:
                path.unlink()
            return row["case"]

        def script(*args):
            subprocess.run([sys.executable, "-B", *args], cwd=tmp, check=True)

        # Workers write disjoint files. Only the caller updates the manifest.
        with ThreadPoolExecutor(max_workers=workers) as pool:
            first = [pool.submit(original, row) for row in read_manifest()]
            suites = {
                "unseen": pool.submit(selector_unseen.generate, tmp / "unseen", COMBO, manifest_only=check),
                "hybrid": pool.submit(hybrid_inputs.materialize, tmp / "hybrid", check),
                "square": pool.submit(script, COMBO / "new_inputs.py", tmp / "square",
                                      *(["--manifest-only"] if check else [])),
                "real": pool.submit(script, COMBO / "selector_real.py",
                                    "--mfeat", ROOT / "raw/uci-mfeat-full.zip",
                                    "--tecator", ROOT / "raw/tecator.dat", "--output", tmp / "real"),
                "science6": pool.submit(script, ROOT / "science/gen_science.py"),
            }
            seen.update(task.result() for task in first)
            print("Verified 51 original products", flush=True)
            for folder, task in suites.items():
                task.result()
                collect(tmp / folder)
    if seen != originals.keys():
        raise ValueError("missing inputs: " + ", ".join(sorted(originals.keys() - seen)))
    print(f"Verified all {len(seen)} input and witness digests", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--scratch", type=Path, default=ROOT)
    args = parser.parse_args()
    scratch = args.scratch.resolve()
    with TemporaryDirectory(dir=scratch) as temporary:
        dest = Path(temporary) / "inputs"
        dest.mkdir()
        generate(dest, args.check)
        if not args.check:
            dest.rename(scratch / "inputs")
