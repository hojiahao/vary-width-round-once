"""Round all exact molecular contractions independently and cross-check energies."""
import argparse
import csv
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import numpy as np


def integers(vector):
    ratios = [float(value).as_integer_ratio() for value in vector]
    denominator = max(q for _, q in ratios)
    return [p * (denominator // q) for p, q in ratios], denominator


def multiply(left, right):
    a = [integers(row) for row in left]
    b = [integers(col) for col in right.T]
    exact_rounded = np.empty((len(a), len(b)))
    for i, (xs, xd) in enumerate(a):
        for j, (ys, yd) in enumerate(b):
            numerator = sum(x*y for x, y in zip(xs, ys))
            exact_rounded[i,j] = float(Fraction(numerator, xd*yd))
    return exact_rounded


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="contains reference.npz and timings.csv")
    parser.add_argument("--prior-energies", type=Path, required=True,
                        help="independent RTX run's archived DF-MP2 measurements.csv")
    args = parser.parse_args()
    data = np.load(args.run/"reference.npz", allow_pickle=False)
    contractions = []
    for i in range(15):
        left, right, output = [data[f"{key}{i}"] for key in "abc"]
        oracle = multiply(left, right)
        mismatch = int(np.count_nonzero(output.view(np.uint64) != oracle.view(np.uint64)))
        contractions.append(dict(call=i, shape=[left.shape[0],left.shape[1],right.shape[1]],
                                 entries=output.size, differences=mismatch))
        if mismatch:
            raise ValueError(f"Incorrectly rounded contraction {i}")
    energies = [float(x) for x in data["energies"]]
    energy_bits = [x.hex() for x in energies]
    with (args.run/"timings.csv").open() as file:
        rows = list(csv.DictReader(file))
    if len(rows) != 40 or any([r[k] for k in ("hf_hex","correlation_hex","total_energy_hex")]
                              != energy_bits for r in rows):
        raise ValueError("Energy records differ from stored bits")
    exact_sum = float(Fraction(energies[0]) + Fraction(energies[1])).hex()
    if exact_sum != energy_bits[2]:
        raise ValueError("Total energy differs from correctly rounded HF + correlation")
    with args.prior_energies.open() as file:
        previous = [r for r in csv.DictReader(file) if r["policy"] == "uniform"]
    if not previous or any([float(r["scf_hartree"]).hex(),r["correlation_hex"],
                            float(r["total_hartree"]).hex()] != energy_bits for r in previous):
        raise ValueError("Energy does not match the independent prior run")
    report = dict(verified_contractions=contractions,
                  total_verified_entries=sum(v["entries"] for v in contractions), differences=0,
                  hf_hartree=energies[0], correlation_hartree=energies[1], total_hartree=energies[2],
                  energy_bits=energy_bits, prior_uniform_rows=len(previous), matching_current_rows=len(rows),
                  independently_rounded_component_sum_hex=exact_sum,
                  scope="All dot products are checked from exact dyadics. The reported molecular energies are compared to the historical run; they remain model-dependent.",
                  inputs_sha256={p.name:checksum(p) for p in (args.run/"reference.npz",args.run/"timings.csv",
                                                               args.prior_energies,Path(__file__))})
    (args.run/"exact-audit.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
