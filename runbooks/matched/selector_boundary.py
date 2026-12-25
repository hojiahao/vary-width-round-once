"""Prospective 48-input A100 boundary trial, generated without timing feedback.

Use generate DIR to write inputs or generate DIR --manifest-only for a CPU
digest check. Use score RUN --calibration CSV after selector_trial.py --short-dot.
"""
import argparse
import json
from pathlib import Path
import random
import struct
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_matched import digest, write_csv

BASE = ((1024, 112, 96), (1792, 192, 224), (768, 160, 384))
REFERENCES = 512
SEED = 27851000
MODES = ("dense", "mixture")


def cases():
    seed = SEED
    for a, b, k in BASE:
        for m, n in ((a, b), (b, a)):
            for q in range(22, 26):
                for mode in MODES:
                    name = f"lattice_{mode}_q{q}_{m}x{n}x{k}_s{seed}"
                    yield dict(split="boundary-short" if k <= 256 else "boundary-long",
                               case=name, m=m, n=n, k=k, distribution=mode, seed=seed,
                               references=REFERENCES), q
                    seed += 1


def channels(a, b, k):
    bound = 2 * k * ((1 << a) - 1) * ((1 << b) - 1)
    product = 1
    q = 0
    for p in range(251, 1, -1):
        if all(p % d for d in range(2, int(p**0.5) + 1)):
            product *= p
            q += 1
            if product > bound:
                return q
    raise ValueError("outside residue basis")


def operand(count, k, width, mode, rng, stream):
    rows = []
    maximum = 0
    pack = struct.Struct(f"<{k}d").pack
    for _ in range(count):
        # A two-gain integer sensor model. No element or bit is forced.
        gain = width - 48 if mode == "dense" or rng.getrandbits(3) == 0 else 0
        row = []
        occupied = 0
        for _ in range(k):
            word = rng.getrandbits(50)
            value = (word >> 2) << (gain if word & 2 else 0)
            occupied |= value
            row.append(-value if word & 1 else value)
        maximum = max(maximum, occupied.bit_length() - (occupied & -occupied).bit_length() + 1)
        stream.write(pack(*row))
        rows.append(row)
    return rows, maximum


def product(path, spec, q):
    m, n, k, seed = (spec[key] for key in ("m", "n", "k", "seed"))
    widths = [w for w in range(60, 101) if channels(w, w, k) == q]
    width = widths[len(widths) // 2]
    with path.open("xb") as out:
        out.write(struct.pack("<4I", m, n, k, REFERENCES))
        a, wa = operand(m, k, width, spec["distribution"], random.Random(3*seed), out)
        bt, wb = operand(n, k, width, spec["distribution"], random.Random(3*seed+1), out)
        if channels(wa, wb, k) != q:
            raise ValueError(f"q mismatch in {path.name}")
        coords = random.Random(3*seed+2).sample(range(m*n), REFERENCES)
        for index in sorted(coords):
            row, col = divmod(index, n)
            # Each input integer has <=48 significant bits. Accumulate exactly
            # in Python integers, then round once to nearest-even binary64.
            total = sum(x*y for x, y in zip(a[row], bt[col]))
            out.write(struct.pack("<Qd", index, float(total)))
    if path.stat().st_size != 16 + 8 * (m+n) * k + 16 * REFERENCES:
        raise ValueError("binary size mismatch")


def generate(output, manifest_only):
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for spec, q in cases():
        path = output / (spec["case"] + ".bin")
        product(path, spec, q)
        rows.append(dict(spec, sha256=digest(path)))
        if manifest_only:
            path.unlink()
    write_csv(output / "manifest.csv", rows)
    print(len(rows), "inputs,", len(rows)*REFERENCES, "exact witnesses, manifest",
          digest(output / "manifest.csv"))


def score(run, calibration):
    import selector_trial_audit as audit
    info = json.loads((run / "provenance.json").read_text())
    if info["rounds"] != 11 or tuple(info["methods"]) != audit.WITH_SHORT_DOT:
        raise ValueError("expected nine policies and eleven rounds")
    records = audit.verify(run, audit.calibration_table(calibration))
    expected = {spec["case"]: (spec, q) for spec, q in cases()}
    if set(expected) != {r["case"] for r in records}:
        raise ValueError("unexpected test matrix")
    for row in records:
        spec, q = expected[row["case"]]
        if any(row[key] != str(value) for key, value in spec.items()) or int(row["uniform_q"]) != q:
            raise ValueError(f"manifest or q drift at {row['case']}")
    short = [r for r in records if int(r["k"]) <= 256]
    long = [r for r in records if int(r["k"]) > 256]
    if any(r["short_dot_selected"] != r["auto_hist32_selected"] for r in long):
        raise ValueError("long control plan mismatch")
    for name, group in [("all", records), ("short", short), ("long", long)]:
        audit.report(name, group)
    for q in range(22, 26):
        audit.report(f"short q={q}", [r for r in short if int(r["uniform_q"]) == q])
    totals = {p: sum(r[p+"_ms"] for r in short) for p in ("short_dot", "auto_hist32", "group32")}
    passed = totals["short_dot"] < min(totals["auto_hist32"], totals["group32"])
    print("PRIMARY", "PASS" if passed else "FAIL", "short totals (ms)", totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    gen = commands.add_parser("generate")
    gen.add_argument("directory", type=Path)
    gen.add_argument("--manifest-only", action="store_true")
    check = commands.add_parser("score")
    check.add_argument("directory", type=Path)
    check.add_argument("--calibration", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "generate":
        generate(args.directory, args.manifest_only)
    else:
        score(args.directory, args.calibration)
