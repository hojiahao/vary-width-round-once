"""Make uncentered Gram products for selector_trial.py from the archived source files.

The five UCI Multiple Features views describe the same 2,000 digits. The fac
view was used in earlier PCA work. Earlier selector runs used Tecator XX^T.
Here Tecator X^T X compares 100 absorbance channels across all 240 samples
from the Tecator Infratec Food and Feed Analyzer.

python3 selector_real.py --mfeat uci-mfeat-full.zip --tecator tecator.dat --output real-inputs
Then give selector_trial.py --inputs real-inputs --manifest real-inputs/manifest.csv.
"""
import argparse
from fractions import Fraction
from functools import lru_cache
import math
from pathlib import Path
import random
import struct
from zipfile import ZipFile

from run_matched import digest, write_csv


MFEAT_SHA = "898a50a7637f1ed5a8cee2493aaa0e7f4d52795c412f59b0969ec7c3046ee7bd"
TECATOR_SHA = "e435c0538cd706473d87525da595d75dbff43a58bf2694104bd948081c3790d7"
VIEWS = {"fou": 76, "kar": 64, "mor": 6, "pix": 240, "zer": 47}
REFERENCES = 512
SEED = 20261223


def products(mfeat, tecator):
    if digest(mfeat) != MFEAT_SHA:
        raise ValueError("UCI Multiple Features archive digest mismatch")
    with ZipFile(mfeat) as archive:
        for view, features in VIEWS.items():
            name = "mfeat-" + view
            with archive.open(name) as source:
                samples = [list(map(float, line.split())) for line in source]
            if len(samples) != 2000 or any(len(row) != features for row in samples):
                raise ValueError(f"unexpected dimensions for {name}")
            yield "mfeat", name + "-xxt", samples
            # The largest feature space also gives a long-inner-dimension Gram.
            if view == "pix":
                yield "mfeat", name + "-xtx", list(zip(*samples))
    if tecator:
        if digest(tecator) != TECATOR_SHA:
            raise ValueError("Tecator source digest mismatch")
        values = tecator.read_bytes().rsplit(b"extrapolation_examples=25", 1)[1].split()
        if len(values) != 240 * 125:
            raise ValueError("unexpected Tecator record count")
        # Each record ends with 22 derived components and three target values.
        samples = [list(map(float, values[i:i+100])) for i in range(0, len(values), 125)]
        yield "tecator", "tecator-xtx", list(zip(*samples))


def witnesses(matrix, seed):
    @lru_cache(maxsize=None)
    def integer_row(i):
        ratios = [x.as_integer_ratio() for x in matrix[i]]
        # Binary64 denominators are powers of two, so the largest is their LCM.
        scale = max(d for _, d in ratios)
        return [n * (scale // d) for n, d in ratios], scale

    m = len(matrix)
    for index in sorted(random.Random(seed).sample(range(m*m), REFERENCES)):
        i, j = divmod(index, m)
        left, da = integer_row(i)
        right, db = integer_row(j)
        exact = Fraction(sum(a*b for a, b in zip(left, right)), da*db)
        rounded = float(exact)
        if not math.isfinite(rounded):
            raise ArithmeticError(f"nonfinite reference at {index}")
        yield struct.pack("<Qd", index, rounded)


def write_product(output, source, name, matrix, seed):
    m, k = len(matrix), len(matrix[0])
    path = output / (name + ".bin")
    row_bytes = struct.Struct(f"<{k}d")
    operand = b"".join(row_bytes.pack(*row) for row in matrix)
    temporary = path.with_suffix(".bin.tmp")
    with temporary.open("wb") as stream:
        stream.write(struct.pack("<IIII", m, m, k, REFERENCES))
        stream.write(operand)
        stream.write(operand)  # B is the transpose of A, stored as B^T.
        stream.writelines(witnesses(matrix, seed))
    temporary.replace(path)
    return dict(split="real-gram", case=name, m=m, n=m, k=k, distribution=source,
                seed=seed, references=REFERENCES, sha256=digest(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mfeat", required=True, type=Path)
    parser.add_argument("--tecator", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = []
    for i, (source, name, matrix) in enumerate(products(args.mfeat, args.tecator)):
        row = write_product(args.output, source, name, matrix, SEED + i)
        manifest.append(row)
        print(name, row["m"], row["n"], row["k"], row["sha256"], flush=True)
    write_csv(args.output / "manifest.csv", manifest)


if __name__ == "__main__":
    main()
