"""New A100 faces for testing an unchanged rule, with integer-exact witnesses."""
import argparse
import math
from pathlib import Path
import random
import struct
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from run_matched import digest, write_csv

SQUARES = ((256, 31), (768, 63), (1536, 91), (544, 160), (896, 240))
RECTANGLES = ((1200, 128, 160), (2304, 256, 240))
SEED = 27893000
COUNT = 512


def operands(rows, k, seed, high, width):
    rng = random.Random(seed)
    matrix = []
    for _ in range(rows):
        gain = 32 if rng.getrandbits(3) < high else 0
        vector = []
        for _ in range(k):
            word = rng.getrandbits(width+2)
            value = (word >> 2) << (gain if word & 2 else 0)
            vector.append(-value if word & 1 else value)
        matrix.append(vector)
    return matrix


def inputs():
    seed = SEED
    for mode, high in (("p125", 1), ("p500", 4)):
        for kind, width, shift in (("integer", 15, 0), ("dyadic", 48, -48)):
            common = dict(distribution=mode, representation=kind, references=COUNT)
            for n, k in SQUARES:
                a = operands(n, k, seed, high, width)
                for pair, bt in (("gram", a), ("rotated", a[1:]+a[:1])):
                    yield dict(common, split="square", pair=pair, m=n, n=n, k=k, seed=seed), a, bt, shift
                seed += 2
            for m, n, k in RECTANGLES:
                a = operands(m, k, seed, high, width)
                bt = operands(n, k, seed+1, high, width)
                for pair, x, y in (("tall", a, bt), ("wide", bt, a)):
                    yield dict(common, split="rect", pair=pair, m=len(x), n=len(y), k=k, seed=seed), x, y, shift
                seed += 2


def materialize(directory, manifest_only):
    directory.mkdir(parents=True, exist_ok=False)
    rows = []
    for spec, a, bt, shift in inputs():
        m, n, k = spec["m"], spec["n"], spec["k"]
        if (a == bt) != (spec["pair"] == "gram"):
            raise ValueError("unexpected operand identity")
        name = "hyb_{distribution}_{representation}_{pair}_{m}x{n}x{k}_{seed}".format(**spec)
        path = directory / (name+".bin")
        pack = struct.Struct(f"<{k}d").pack
        with path.open("xb") as f:
            f.write(struct.pack("<4I", m, n, k, COUNT))
            for vector in a+bt:
                f.write(pack(*(math.ldexp(x, shift) for x in vector)))
            coords = random.Random(spec["seed"]+SEED).sample(range(m*n), COUNT)
            for offset in sorted(coords):
                i, j = divmod(offset, n)
                total = sum(x*y for x, y in zip(a[i], bt[j]))
                # All inputs have <=48 significant bits. The common power-of-two
                # rescaling stays in the normal range, so the only rounding is float(total).
                f.write(struct.pack("<Qd", offset, math.ldexp(float(total), 2*shift)))
        rows.append(dict(case=name, **spec, sha256=digest(path)))
        if manifest_only:
            path.unlink()
    write_csv(directory/"manifest.csv", rows)
    print(len(rows), "products,", COUNT*len(rows), "witnesses,", digest(directory/"manifest.csv"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--manifest-only", action="store_true")
    args = parser.parse_args()
    materialize(args.output, args.manifest_only)
