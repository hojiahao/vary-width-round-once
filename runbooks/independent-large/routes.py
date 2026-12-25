"""Replay the wide and modular arithmetic for the 456 prespecified CPU reference dots."""
import argparse
from bisect import bisect_right
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import struct

from check import N, PRIMES, PRODUCTS, check, read_csv, require


def align(words, expected_width):
    """Decode each binary64 field and align its signed integer at a common exponent."""
    nonzero = []
    for index, word in enumerate(words):
        biased = (word >> 52) & 2047
        require(biased != 2047, "Nonfinite operand")
        mantissa = word & ((1 << 52) - 1)
        if biased:
            mantissa += 1 << 52
        if mantissa:
            trailing = (mantissa & -mantissa).bit_length() - 1
            exponent = max(1, biased) - 1075 + trailing
            integer = mantissa >> trailing
            nonzero.append((index, -integer if word >> 63 else integer, exponent))
    scale = min((t[2] for t in nonzero), default=0)
    values = [0] * N
    for index, integer, exponent in nonzero:
        values[index] = integer << (exponent - scale)
    require(max(v.bit_length() for v in values) == expected_width, "Inconsistent operand width")
    return values, scale


def round_once(value, exponent):
    """Explicit nearest-even rounding, followed by exact binary64 assembly."""
    magnitude = abs(value)
    shift = max(magnitude.bit_length() - 53, -1074 - exponent, 0)
    head, tail = divmod(magnitude, 1 << shift)
    if tail * 2 > (1 << shift) or (tail * 2 == (1 << shift) and head % 2):
        head += 1
    result = math.ldexp(float(head), exponent + shift)
    return -result if value < 0 else result


def group_maxima(widths, bin_width):
    labels = [(w + bin_width - 1) // bin_width if bin_width else 0 for w in widths]
    maxima = {}
    for label, width in zip(labels, widths):
        maxima[label] = max(width, maxima.get(label, 0))
    return [maxima[label] for label in labels]


def evaluate(left, right, a, b):
    x, xscale = left
    y, yscale = right
    bound = 2 * N * ((1 << a) - 1) * ((1 << b) - 1)
    channels = bisect_right(PRODUCTS, bound) + 1 if bound else 0
    if channels > len(PRIMES) or N * 125**2 > 2**31 - 1:
        value = sum(u * v for u, v in zip(x, y))
        route = "wide"
    else:
        # Use the actual prime prefix and accumulate centered residue products.
        value, modulus = 0, 1
        for p in PRIMES[:channels]:
            half = p // 2
            dot = sum(((u + half) % p - half) * ((v + half) % p - half)
                      for u, v in zip(x, y))
            require(-(1 << 31) <= dot < 1 << 31, "INT32 plane overflow")
            digit = ((dot - value) * pow(modulus, -1, p)) % p
            value += modulus * digit
            modulus *= p
        if 2 * value > modulus:
            value -= modulus
        require(2 * abs(value) <= bound < modulus, "Invalid signed reconstruction")
        route = str(channels)
    return route, round_once(value, xscale + yscale).hex()


def replay(folder):
    rows = read_csv(folder / "exact-references.csv")
    widths = read_csv(folder / "widths.csv")
    choices = {r["call"]: int(r["bin"]) for r in read_csv(folder / "plans.csv")
               if r["cpu_replay_selected"] == "True"}
    left_ids = sorted({int(row["i"]) for row in rows})
    right_ids = sorted({int(row["j"]) for row in rows})
    operand_file = folder / "sampled-vectors.bin"
    vector = struct.Struct(f"<{N}Q")
    offsets = {}
    for key, ids in (("x", left_ids), ("mx_lower", right_ids), ("residual_lower", right_ids)):
        for index in ids:
            offsets[key, index] = len(offsets) * vector.size
    require(operand_file.stat().st_size == len(offsets) * vector.size, "Unexpected operand size")
    checks, counts = [], {}
    with operand_file.open("rb") as source:
        def load(key, index):
            source.seek(offsets[key, index])
            words = vector.unpack(source.read(vector.size))
            return align(words, int(widths[index][key]))

        for call, key, reference in (("orthogonality", "mx_lower", "gram_ref"),
                                     ("residual", "residual_lower", "residual_ref")):
            maxima = {}
            for policy, width in (("uniform", 0), ("mixed", choices[call])):
                maxima[policy] = [group_maxima([int(w[k]) for w in widths], width)
                                  for k in ("x", key)]
            counts[call] = {"uniform": Counter(), "mixed": Counter()}
            for row in rows:
                i, j = int(row["i"]), int(row["j"])
                left, right = load("x", i), load(key, j)
                record = dict(call=call, i=str(i), j=str(j), reference=row[reference])
                for policy, (wx, wy) in maxima.items():
                    route, result = evaluate(left, right, wx[i], wy[j])
                    require(result == row[reference], f"{call} {policy} mismatch at ({i}, {j})")
                    record[policy + "_prefix"] = route
                    record[policy + "_hex"] = result
                    counts[call][policy][route] += 1
                checks.append(record)
    summary = dict(cpu_emulated=True, dense_references=len(checks),
                   policy_comparisons=2 * len(checks), bit_mismatches=0, counts=counts,
                   operands_sha256=hashlib.sha256(operand_file.read_bytes()).hexdigest())
    return checks, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--write", action="store_true", help="save a new replay alongside CPU records")
    args = parser.parse_args()
    check(args.folder, args.inputs or args.folder.parent / "inputs")
    rows, summary = replay(args.folder)
    table = args.folder / "route-checks.csv"
    report = args.folder / "route-summary.json"
    if args.write:
        if table.exists() or report.exists():
            parser.error("The output folder already contains a route replay")
        with table.open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        report.write_text(json.dumps(summary, indent=2) + "\n")
    else:
        require(rows == read_csv(table), "Changed replay rows")
        require(summary == json.loads(report.read_text()), "Changed replay summary")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
