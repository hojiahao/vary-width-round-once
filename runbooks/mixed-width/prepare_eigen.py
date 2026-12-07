"""Rebuild both real scientific products from the archived eigenvectors and check all operand digests."""
import argparse
import csv
import json
from pathlib import Path
import struct
import sys

import numpy as np
from scipy.io import mmread

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("source", type=Path)
parser.add_argument("destination", type=Path)
args = parser.parse_args()
source, destination = args.source, args.destination
sys.path.insert(0, str(source.resolve()))
from experiment import out, enclose, dp, sha

destination.mkdir(exist_ok=True, parents=True)
for case in ("PPE354", "PPE3594"):
    matrices = []
    for label in "AB":
        mat = mmread(source / f"ELSES_MATRIX_{case}_{label}.mtx").tocsr()
        mat.sort_indices()
        mat.indices = mat.indices.astype(np.int32)
        mat.indptr = mat.indptr.astype(np.int32)
        matrices.append(mat)
    x = np.load(source / f"{case}-eigenvectors.npy", mmap_mode="r")
    n = len(x)
    expected = json.loads((source / f"{case}-operands.json").read_text())
    assert sha(x) == expected["x"]
    spectrum = np.load(source / f"{case}-endpoints.npz")
    alo, ahi = enclose(matrices[0], x)
    blo, bhi = enclose(matrices[1], x)
    rlo, rhi = np.empty_like(x), np.empty_like(x)
    berr, rerr = np.empty(n), np.empty(n)
    assert out.residual_enclosure(n, *[dp(z) for z in (spectrum["values"], alo, ahi, blo, bhi, rlo, rhi, berr, rerr)]) == 0
    del alo, ahi, bhi, rhi
    assert np.array_equal(berr, spectrum["berr"]) and np.array_equal(rerr, spectrum["rerr"])
    with (source / f"{case}-witness.csv").open() as f:
        witnesses = list(csv.DictReader(f))
    for name, right, key, output in [("orthogonality", blo, "blo", "gproduct"), ("residual", rlo, "rlo", "rproduct")]:
        assert sha(right) == expected[key]
        path = destination / f"{case}-{name}.bin"
        temporary = path.with_suffix(".building")
        with temporary.open("wb") as f:
            f.write(struct.pack("<4I", n, n, n, len(witnesses)))
            for side in (x, right):
                for i in range(0, n, 32):
                    f.write(np.ascontiguousarray(side[:, i:i+32].T, dtype="<f8").tobytes())
            for w in witnesses:
                f.write(struct.pack("<Qd", int(w["i"])*n+int(w["j"]), float.fromhex(w[output])))
        temporary.rename(path)
        print(path, expected["x"], expected[key], len(witnesses), flush=True)
    del x, right, blo, rlo
