"""Replay the archived polymer products with exact integer norm bounds."""

import argparse
import csv
from fractions import Fraction
import hashlib
from itertools import product
import math
from pathlib import Path
import struct

from check import channels, make_basis, make_tables


PREFIXES, _ = make_tables(make_basis(False))


def scaled(row):
    """Use each row's lowest occupied binary exponent as its unit."""
    ratios = [x.as_integer_ratio() for x in row]
    # The largest denominator fixes the low bit unless all values are integers.
    denominator = max(d for _, d in ratios)
    if denominator > 1:
        shift = denominator.bit_length() - 1
        return [v << (shift + 1 - d.bit_length()) for v, d in ratios], -shift
    low = min((abs(v) & -abs(v) for v, _ in ratios if v), default=1)
    shift = low.bit_length() - 1
    return [v >> shift for v, _ in ratios], shift


def norms(row):
    values, _ = scaled(row)
    magnitudes = list(map(abs, values))
    return max(magnitudes), sum(magnitudes), sum(x * x for x in magnitudes)


def group_key(peak, size):
    return (peak.bit_length() + size - 1) // size if size else 0


def groups(profiles, size):
    out = {}
    for profile in profiles:
        key = group_key(profile[0], size)
        count, old = out.get(key, (0, (0, 0, 0)))
        out[key] = count + 1, tuple(map(max, old, profile))
    return out


def bounds(left, right, k):
    x, l1x, squared_x = left
    y, l1y, squared_y = right
    width = k * ((1 << x.bit_length()) - 1) * ((1 << y.bit_length()) - 1)
    holder = min(l1x * y, x * l1y)
    cauchy = math.isqrt(squared_x * squared_y)
    return width, min(width, holder, cauchy)


def inspect(path, digest):
    """Stream one row at a time, then check the stored exact-dot witnesses."""
    with path.open("rb") as f:
        sha = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b""):
            sha.update(block)
        assert sha.hexdigest() == digest
        f.seek(0)
        m, n, k, count = struct.unpack("<4I", f.read(16))
        assert k * 125**2 <= 2**31 - 1
        row = struct.Struct(f"<{k}d")
        left = [norms(row.unpack(f.read(row.size))) for _ in range(m)]
        right = [norms(row.unpack(f.read(row.size))) for _ in range(n)]
        witnesses = list(struct.iter_unpack("<Qd", f.read()))
        assert len(witnesses) == count > 0
        for offset, expected in witnesses:
            i, j = divmod(offset, n)
            f.seek(16 + i * row.size)
            a, e = scaled(row.unpack(f.read(row.size)))
            f.seek(16 + (m + j) * row.size)
            b, g = scaled(row.unpack(f.read(row.size)))
            dot = sum(x * y for x, y in zip(a, b))
            assert abs(dot) <= bounds(left[i], right[j], k)[1]
            exact = Fraction(dot) * Fraction(2)**(e + g)
            assert float(exact).hex() == expected.hex()
    return left, right, k, count


def report(root, path, digest):
    left, right, k, count = inspect(path, digest)
    with (root / "raw" / f"{path.stem}-blocks.csv").open(newline="") as f:
        reference = {(int(r["bin"]), int(r["row_bin"]), int(r["col_bin"])): int(r["baseline_q"])
                     for r in csv.DictReader(f) if r["segments"] == "1"}
    for size in (0, 8, 32):
        rows, cols = groups(left, size), groups(right, size)
        saved = old_work = switched = new_work = fewer = common = 0
        for (i, (m, x)), (j, (n, y)) in product(rows.items(), cols.items()):
            width, norm = bounds(x, y, k)
            old = channels(PREFIXES, 2 * width)
            new = channels(PREFIXES, 2 * norm)
            assert (old if old is not None else -1) == reference.pop((size, i, j))
            if old is None:
                if new is not None:
                    switched += m * n
                    new_work += m * n * k * new
                continue
            assert new is not None and new <= old
            common += 1
            fewer += old > new
            old_work += m * n * k * old
            saved += m * n * k * (old - new)
        pct = f"{100 * saved / old_work:.5f}" if old_work else "NA"
        print(f"{path.stem},{size},{count},{len(rows)*len(cols)},{common},{fewer},"
              f"{old_work},{saved},{pct},{switched},{new_work}", flush=True)
    assert not reference


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable all checks")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="a100-mixed-segment-study/segments directory")
    parser.add_argument("--case", choices=("PPE354", "PPE3594"), help="limit to one case")
    args = parser.parse_args()
    root = args.archive
    with (root / "capture-fingerprints.tsv").open() as f:
        hashes = {Path(name).name: digest for digest, _, name in csv.reader(f, delimiter="\t")}
    print("product,bin,witnesses,rectangles,old_modular,fewer_q,old_macs,saved_macs,"
          "saved_pct,wide_to_modular_outputs,extra_macs")
    for case in ([args.case] if args.case else ["PPE354", "PPE3594"]):
        for call in ("orthogonality", "residual"):
            path = root / "inputs" / f"{case}-{call}.bin"
            report(root, path, hashes[path.name])


if __name__ == "__main__":
    main()
