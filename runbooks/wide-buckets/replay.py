"""Replay exact archived PPE plans. Run with python3 replay.py <A100 archive>.

No CUDA or third-party Python packages required. The CPU scan uses g++ and
one thread. The resulting CSV compares plans, not kernel timings.
"""
import ast
from bisect import bisect_right
from collections import defaultdict
import csv
import ctypes as ct
import hashlib
from itertools import accumulate
import json
import math
import mmap
import operator
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent
PRIMES = [p for p in range(251, 1, -1)
          if all(p % divisor for divisor in range(2, math.isqrt(p)+1))]
PRODUCTS = list(accumulate(PRIMES, operator.mul))


def header(file, shape):
    if file.read(8) != b"\x93NUMPY\x01\x00" or sys.byteorder != "little":
        raise ValueError("expected NPY v1 on little-endian CPU")
    length = int.from_bytes(file.read(2), "little")
    info = ast.literal_eval(file.read(length).decode("ascii"))
    if info != dict(descr="<f8", fortran_order=False, shape=shape):
        raise ValueError(info)
    return file.tell()


def read_matrix(path, n, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"unexpected input {path}")
    rows = [[] for _ in range(n)]
    with path.open() as f:
        for line in f:
            if not line.startswith("%"):
                break
        m, k, count = map(int, line.split())
        if (m, k) != (n, n):
            raise ValueError((m, k))
        for _ in range(count):
            a, b, value = next(f).split()
            i, j = int(a)-1, int(b)-1
            rows[i].append((j, float(value)))
            if i != j:
                rows[j].append((i, float(value)))
    starts, indices, data = [0], [], []
    for row in rows:
        for column, value in sorted(row):
            indices.append(column)
            data.append(value)
        starts.append(len(data))
    return ((ct.c_int * (n+1))(*starts), (ct.c_int * len(indices))(*indices),
            (ct.c_double * len(data))(*data))


def operands(archive, case, lib):
    n = int(case.removeprefix("PPE"))
    folder = archive / "results" / case
    spec = json.loads((folder / "environment.json").read_text())["inputs"]
    mats = {}
    for label in ("A", "B"):
        name = f"ELSES_MATRIX_{case}_{label}.mtx"
        mats[label] = read_matrix(archive / "source" / name, n, spec[name])
    with ZipFile(folder / f"{case}-endpoints.npz") as data, data.open("values.npy") as f:
        header(f, (n,))
        lam = (ct.c_double * n).from_buffer_copy(f.read())
    expected = json.loads((folder / f"{case}-operands.json").read_text())
    digests = {name: hashlib.sha256() for name in ("x", "blo", "rlo")}
    lows = {k: (ct.c_int * n)(*[3000]*n) for k in digests}
    highs = {k: (ct.c_int * n)(*[-3000]*n) for k in digests}
    block = 32
    alo, blo, bhi = [(ct.c_double * (block*n))() for _ in range(3)]
    with (folder / f"{case}-eigenvectors.npy").open("rb") as f:
        offset = header(f, (n, n))
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY) as mapping:
            x = ct.c_void_p(ct.addressof(ct.c_char.from_buffer(mapping, offset)))
            for start in range(0, n, block):
                rows = min(block, n-start)
                for label, dst, up in [("A", alo, False), ("B", blo, False), ("B", bhi, True)]:
                    pointers, cols, values = mats[label]
                    first = ct.byref(pointers, start*ct.sizeof(ct.c_int))
                    if lib.sparse(rows, n, first, cols, values, x, dst, int(up)):
                        raise ArithmeticError("directed rounding unavailable")
                if lib.residual(rows, n, lam, alo, blo, bhi):
                    raise ArithmeticError("residual bounds unavailable")
                part = (ct.c_double * (rows*n)).from_address(x.value + start*n*8)
                for name, matrix in (("x", part), ("blo", blo), ("rlo", alo)):
                    digests[name].update(memoryview(matrix).cast("B")[:rows*n*8])
                    lib.scan(rows, n, matrix, lows[name], highs[name])
    for name, digest in digests.items():
        if expected[name] != digest.hexdigest():
            raise ValueError(f"archive hash mismatch for {case} {name}")
    return {name: [max(0, h-l+1) for h, l in zip(highs[name], lows[name])]
            for name in digests}


def channels(a, b, k):
    if not a or not b:
        return 0
    if k*125**2 > 2**31-1:
        return -1
    bound = 2*k*((1 << a)-1)*((1 << b)-1)
    count = bisect_right(PRODUCTS, bound) + 1
    return count if count <= len(PRODUCTS) else -1


def partition(widths, step):
    buckets = defaultdict(list)
    for i, w in enumerate(widths):
        buckets[(w+step-1)//step].append(i)
    return [(max(widths[i] for i in ids), ids) for _, ids in sorted(buckets.items())]


def collapse(groups, other, k):
    # Only whole groups that take the wide path against every positive
    # opposing group can coalesce. Keep the zero block distinct.
    smallest = min((w for w, ids in other if w), default=0)
    for i, (w, ids) in enumerate(groups):
        if channels(w, smallest, k) < 0:
            tail = [j for _, indices in groups[i:] for j in indices]
            return groups[:i] + [(groups[-1][0], tail)]
    return groups


def plan(rows, cols, k):
    rectangle_count = len(rows)*len(cols)
    wide_rectangles, wide_points, ranges = 0, 0, 0
    route = {}
    column_count = sum(len(ids) for _, ids in cols)
    for a, rid in rows:
        last_wide = False
        # Each entry is a route (-1/0/positive channel count) keyed by
        # the original column ID. One byte string is shared per row group.
        destinations = bytearray(column_count)
        for b, cid in cols:
            q = channels(a, b, k)
            if q < 0:
                wide_rectangles += 1
                wide_points += len(rid)*len(cid)
                ranges += not last_wide
            last_wide = q < 0
            for j in cid:
                destinations[j] = q+1
        for i in rid:
            route[i] = destinations
    # The all-wide case is dispatched in natural order without a range table.
    if wide_rectangles <= 1 or wide_rectangles == rectangle_count:
        ranges = 0
    return (rectangle_count, wide_rectangles, wide_points, ranges), route


def compare(rows, cols, k):
    new_rows, new_cols = collapse(rows, cols, k), collapse(cols, rows, k)
    for before, after in ((rows, new_rows), (cols, new_cols)):
        ids = [j for _, indices in before for j in indices]
        if sorted(ids) != list(range(len(ids))) or ids != [j for _, sub in after for j in sub]:
            raise ValueError("invalid ID permutation")
    old, first = plan(rows, cols, k)
    new, second = plan(new_rows, new_cols, k)
    if old[2] != new[2] or first != second:
        raise ValueError("output route changed")
    return old, new


def check_boundaries():
    # The approximate cutoff 335−1−ceil(log2(2K)) = 321 would merge
    # the 322-bit group too, although it can still use 54 channels.
    if channels(322, 1, 3594) != 54 or channels(353, 1, 3594) != -1:
        raise ValueError("the boundary example no longer applies")
    for step in (4, 8, 16, 32):
        for k in (1, 3594, 137438, 137439):
            for x, y in [([0], [0, 353, 400]), ([0, 322, 353, 402], [1, 0]),
                         ([401, 400, 65, 80, 0], [1, 80, 402, 0, 2])]:
                rows, cols = partition(x, step), partition(y, step)
                compare(rows, cols, k)
                compare(cols, rows, k)


def main(archive):
    check_boundaries()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "call", "bin", "old_rects", "new_rects", "old_wide", "new_wide",
                     "old_ranges", "new_ranges", "wide_outputs", "checked_outputs", "route_changes"])
    with tempfile.TemporaryDirectory(dir=HERE) as folder:
        binary = Path(folder) / "scan.so"
        subprocess.run(["g++", "-O2", "-std=c++20", "-ffp-contract=off", "-frounding-math",
                        "-shared", "-fPIC", str(HERE/"scan.cpp"), "-o", str(binary)], check=True)
        lib = ct.CDLL(str(binary))
        lib.scan.restype = None
        for case in ("PPE354", "PPE3594"):
            widths = operands(archive, case, lib)
            k = len(widths["x"])
            with (archive / "results" / case / f"{case}-plans.csv").open() as f:
                for row in csv.DictReader(f):
                    step = int(row["bin"])
                    if not step:
                        continue
                    key = {"orthogonality": "blo", "residual": "rlo"}[row["call"]]
                    rows = partition(widths["x"], step)
                    cols = partition(widths[key], step)
                    old, new = compare(rows, cols, k)
                    if old[:3] != tuple(int(row[name]) for name in
                                        ("rectangles", "fallback_rectangles", "fallback_outputs")):
                        raise ValueError("original plan not reproduced")
                    writer.writerow([case, row["call"], step, old[0], new[0], old[1], new[1],
                                     old[3], new[3], old[2], k*k, 0])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
