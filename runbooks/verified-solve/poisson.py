"""Generate a sparse 3-D Poisson stress case and preflight C-XSC on the CPU."""
import argparse
import math
import os
import struct
import subprocess
from fractions import Fraction
from pathlib import Path

import prepare
from check import inspect_solve, require


GRID = (32, 16, 16)
CASE = "poisson8192"
SHA256 = "1cf1bccee3313f9cd7f361b0445adf81c8d30a1b17409e5c147e63af37d03d5d"


def write_matrix(path, grid):
    """Write the lower triangle in x-fastest order, with zero Dirichlet data."""
    nx, ny, nz = grid
    n = math.prod(grid)
    lower = n + (nx - 1)*ny*nz + nx*(ny - 1)*nz + nx*ny*(nz - 1)
    with path.open("x", encoding="ascii", newline="\n") as out:
        print("%%MatrixMarket matrix coordinate real symmetric", file=out)
        print(n, n, lower, file=out)
        for i in range(n):
            row = i + 1
            if i >= nx*ny:
                print(row, row - nx*ny, -1, file=out)
            if (i // nx) % ny:
                print(row, row - nx, -1, file=out)
            if i % nx:
                print(row, row - 1, -1, file=out)
            print(row, row, 6, file=out)


def check_residual(data, grid, *, paired=False):
    """Independently check e1 in A[X] in exact dyadic arithmetic."""
    nx, ny, nz = grid
    fmt = "<dd16x" if paired else "<dd"
    require(len(data) == math.prod(grid)*struct.calcsize(fmt), "solution length")
    bounds = [(Fraction(lo), Fraction(hi)) for lo, hi in struct.iter_unpack(fmt, data)]
    for i, (lo, hi) in enumerate(bounds):
        require(0 < lo <= hi, f"Poisson positive solution at row {i + 1}")
        lower, upper = 6*lo, 6*hi
        for stride, length in ((1, nx), (nx, ny), (nx*ny, nz)):
            coord = (i // stride) % length
            if coord > 0:
                left_lo, left_hi = bounds[i - stride]
                lower -= left_hi
                upper -= left_lo
            if coord + 1 < length:
                right_lo, right_hi = bounds[i + stride]
                lower -= right_hi
                upper -= right_lo
        require(lower <= int(i == 0) <= upper, f"Poisson residual at row {i + 1}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path, help="CPU compare executable built by build.py")
    parser.add_argument("output", type=Path, help="fresh CPU preflight directory")
    parser.add_argument("--smoke", action="store_true", help="use a 4 by 4 by 4 grid")
    parser.add_argument("--threads", type=int, required=True)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("positive thread count required")
    grid = (4, 4, 4) if args.smoke else GRID
    n = math.prod(grid)
    name = f"poisson{n}"
    args.output.mkdir(parents=True, exist_ok=False)
    matrix = args.output / f"{name}.txt"
    write_matrix(matrix, grid)
    if grid == GRID:
        prepare.verify(matrix, SHA256)
    prefix = args.output / f"{name}-{args.threads}"
    env = dict(os.environ, OMP_NUM_THREADS=str(args.threads), OPENBLAS_NUM_THREADS=str(args.threads),
               OMP_DYNAMIC="FALSE", OMP_WAIT_POLICY="PASSIVE")
    # One warm-up and one measured solve check feasibility before the paired run.
    with prefix.with_suffix(".csv").open("x") as csv_log, prefix.with_suffix(".log").open("x") as log:
        subprocess.run([args.binary.resolve(), matrix, "1", prefix], check=True, env=env,
                       stdout=csv_log, stderr=log)
    inspect_solve(args.output, name, n, args.threads, 1, [])
    for rep in (-1, 0):
        check_residual((args.output / f"{prefix.name}-{rep}.bin").read_bytes(), grid)
    print(f"{name}: two CPU solves passed inclusion and exact interval residual checks")


if __name__ == "__main__":
    main()
