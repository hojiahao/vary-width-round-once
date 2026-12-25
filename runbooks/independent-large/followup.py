"""Check the seven out-of-interval gvx estimates using exact gvd residuals."""
import argparse
import ast
import csv
from fractions import Fraction
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import struct
from zipfile import ZipFile

BOOK = Path(__file__).resolve().parent
N = 3562
VECTOR = struct.Struct(f"<{N}d")


def npy_payload(stream, shape):
    if stream.read(8) != b"\x93NUMPY\x01\x00":
        raise ValueError("Expected NPY 1.0")
    length = int.from_bytes(stream.read(2), "little")
    header = ast.literal_eval(stream.read(length).decode("ascii"))
    if header != {"descr": "<f8", "fortran_order": False, "shape": shape}:
        raise ValueError(header)
    return stream.read()


def columns_from_run(folder, indices):
    digest = json.loads((folder / "BCSST24-operands.json").read_text())["x"]
    with (folder / "BCSST24-eigenvectors.npy").open("rb") as stream:
        data = npy_payload(stream, (N, N))
    if len(data) != N * N * 8 or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Full eigenvector matrix disagrees with the run record")
    return b"".join(data[8 * j:8 * j + 8] for i in indices for j in range(i, N * N, N))


def read_pencil(inputs):
    frozen = json.loads((BOOK / "frozen.json").read_text())["inputs"]
    entries = []
    for role in "km":
        path = inputs / f"bcsst{role}24.mtx.gz"
        if hashlib.sha256(path.read_bytes()).hexdigest() != frozen[path.name]["sha256"]:
            raise ValueError(path)
        with gzip.open(path, "rt") as stream:
            next(stream)
            next(stream)
            for line in stream:
                i, j, value = line.split()
                num, den = float(value).as_integer_ratio()
                entries.append((role, int(i) - 1, int(j) - 1, num, den))
    # Binary64 denominators are powers of two. A common multiplier on K and M
    # cancels from the generalized eigenproblem and the residual quotient.
    scale = max(row[-1] for row in entries)
    stiffness, mass = [], [0] * N
    for role, i, j, num, den in entries:
        value = num * (scale // den)
        if role == "k":
            stiffness.append((i, j, value))
        elif i == j:
            mass[i] = value
    if min(mass) <= 0:
        raise ValueError("Expected positive diagonal mass")
    return stiffness, mass


def distance_squared(stiffness, mass, vector, estimate):
    fractions = [v.as_integer_ratio() for v in vector]
    scale = max(den for _, den in fractions)
    x = [num * (scale // den) for num, den in fractions]
    kx = [0] * N
    for i, j, value in stiffness:
        kx[i] += value * x[j]
        if i != j:
            kx[j] += value * x[i]
    num, den = estimate.as_integer_ratio()
    # The common eigenvector scale cancels. Keep the residual numerator as
    # integers, then divide by the diagonal mass entries in exact arithmetic.
    residual = [den * a - num * m * v for a, m, v in zip(kx, mass, x)]
    norm2 = sum(m * v * v for m, v in zip(mass, x))
    return sum(Fraction(r * r, m) for r, m in zip(residual, mass)) / (den * den * norm2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=BOOK / "gpu-a100")
    parser.add_argument("--write", action="store_true", help="Extract columns from the full run")
    args = parser.parse_args()
    folder = args.folder
    with ZipFile(folder / "BCSST24-endpoints.npz") as archive:
        values, lower, upper = [
            VECTOR.unpack(npy_payload(archive.open(name + ".npy"), (N,)))
            for name in ("values", "lower", "upper")
        ]
    with (folder / "gvx.npy").open("rb") as stream:
        other = VECTOR.unpack(npy_payload(stream, (N,)))
    indices = [i for i in range(N) if not lower[i] <= other[i] <= upper[i]]
    if len(indices) != 7:
        raise ValueError("Unexpected number of gvx differences")
    path = folder / "followup-columns.bin"
    columns = columns_from_run(folder, indices) if args.write else path.read_bytes()
    if len(columns) != len(indices) * VECTOR.size:
        raise ValueError("Truncated eigenvector sample")
    stiffness, mass = read_pencil(folder.parent / "inputs")
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["index_zero_based", "gvd", "gvx", "lower", "upper", "residual_radius_upper"])
    for j, i in enumerate(indices):
        x = VECTOR.unpack_from(columns, j * VECTOR.size)
        bound = distance_squared(stiffness, mass, x, values[i])
        radius = math.nextafter(math.sqrt(float(bound)), math.inf)
        center = Fraction(values[i])
        clearance = min(center - Fraction(lower[i]), Fraction(upper[i]) - center)
        if not (bound <= Fraction(radius)**2 and Fraction(radius) <= clearance):
            raise ValueError(f"Residual failed to certify index {i}")
        writer.writerow([i, values[i], other[i], lower[i], upper[i], radius])
    report = folder / "followup.csv"
    if args.write:
        path.write_bytes(columns)
        report.write_text(out.getvalue())
    elif report.read_text() != out.getvalue():
        raise ValueError("Follow-up results differ from the archive")
    print(f"Exact residuals establish eigenvalue existence in all {len(indices)} intervals.")


if __name__ == "__main__":
    main()
