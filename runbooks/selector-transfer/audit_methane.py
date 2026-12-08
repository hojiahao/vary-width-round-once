"""Audit methane's stored binary64 products and molecular-energy references."""
import argparse
import csv
import json
import statistics
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path

import numpy as np

from audit_dfmp2 import checksum, multiply


def high_precision_mp2(data):
    """Reconstruct closed-shell MP2 using the stored integrals and orbitals."""
    with localcontext() as ctx:
        ctx.prec = 70
        e = [Decimal.from_float(float(x)) for x in data["mo_energy"]]
        nocc = np.count_nonzero(data["mo_occ"])
        if nocc != 5 or not np.array_equal(data["mo_occ"][:nocc], np.full(nocc, 2.0)):
            raise ValueError("Unexpected orbital occupation")
        total = Decimal(0)
        index = 0
        virtual = e[nocc:]
        for i in range(nocc):
            for j in range(i+1):
                kab = [[Decimal.from_float(float(k)) for k in row] for row in data[f"c{index}"]]
                index += 1
                for a, ea in enumerate(virtual):
                    for b, eb in enumerate(virtual):
                        amp = kab[a][b]
                        numerator = amp*amp if i==j else 2*amp*(2*amp - kab[b][a])
                        total += numerator / (e[i]+e[j]-ea-eb)
        return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    dest = parser.parse_args().directory
    data = np.load(dest/"reference.npz", allow_pickle=False)
    checks = []
    for i in range(15):
        a, b, c = [data[f"{key}{i}"] for key in "abc"]
        exact = multiply(a, b)
        differences = int(np.count_nonzero(exact.view(np.uint64) != c.view(np.uint64)))
        checks.append(dict(call=i, shape=[a.shape[0],a.shape[1],b.shape[1]], differences=differences, entries=c.size))
        if differences:
            raise ValueError("Invalid contraction")
    energies = data["energies"].tolist()
    bits = [x.hex() for x in energies]
    if float(Fraction(energies[0])+Fraction(energies[1])).hex() != bits[2]:
        raise ValueError("Energy addition incorrect")
    rows = list(csv.DictReader((dest/"timings.csv").read_text().splitlines()))
    if len(rows)!=40 or any([r[k] for k in ("hf_hex","correlation_hex","total_energy_hex")] != bits for r in rows):
        raise ValueError("Energy records differ")
    reference = high_precision_mp2(data)
    corr_error = float(abs(reference - Decimal.from_float(energies[1])))
    native = json.loads((dest/"native-energy.json").read_text())
    if native["certified_hex"] != bits or corr_error > 1e-12 or max(map(abs,native["differences_hartree"])) > 1e-12:
        raise ValueError("Molecular energy disagreement exceeds 1e-12 Hartree")
    rr = {i:{r["method"]:r for r in rows if int(r["round"])==i} for i in range(1,8)}
    paired = {}
    for method in ("uniform","group8","group32","auto-mixed"):
        differences = [float(r[method]["total_ms"]) - float(r["auto-time"]["total_ms"]) for r in rr.values()]
        paired[method] = dict(saving_new_ms=statistics.median(differences), wins=sum(v>0 for v in differences), rounds=differences)
    report = dict(contractions=checks, total_entries=sum(row["entries"] for row in checks),
                  differences=0, energies_hartree=energies, uniform_energy_bits=bits,
                  matching_energy_records=len(rows), native_cpu_differences_hartree=native["differences_hartree"],
                  correlation_reconstructed_70digit=str(reference), absolute_energy_discrepancy_hartree=corr_error,
                  paired_new_vs_baseline=paired, timing_medians_ms={
                      method:statistics.median(float(r[method]["total_ms"]) for r in rr.values()) for method in rr[1]},
                  input_hashes={p.name:checksum(p) for p in (dest/"timings.csv", dest/"reference.npz",
                      dest/"native-energy.json",Path(__file__),Path(__file__).with_name("audit_dfmp2.py"))})
    (dest/"exact-audit.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
