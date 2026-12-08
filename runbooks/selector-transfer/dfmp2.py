"""Five certified-GEMM policies in PySCF's native molecular energy calculation."""
import argparse
import csv
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import random
from contextlib import nullcontext
from time import perf_counter_ns
from types import FunctionType
from unittest.mock import patch

import h5py
import numpy as np
import pyscf
import scipy
from pyscf import gto, lib, scf
from pyscf.mp import dfmp2_native as dfmp2
from threadpoolctl import threadpool_info, threadpool_limits

POLICIES = {"uniform": 0, "group8": 8, "group32": 32, "auto-mixed": -2, "auto-time": -3}
GEOMETRY = {
    "water": "O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587",
    "methane": ("C 0 0 0; H 0.629118 0.629118 0.629118; H 0.629118 -0.629118 -0.629118; "
                "H -0.629118 0.629118 -0.629118; H -0.629118 -0.629118 0.629118"),
}
DP = C.POINTER(C.c_double)


class MolecularLibrary:
    def __init__(self, dot):
        self.dot = dot

    def __getattr__(self, name):
        return getattr(lib, name)


def product(fn, a, b, policy):
    left = np.ascontiguousarray(a, dtype=np.float64)
    right = np.ascontiguousarray(b.T, dtype=np.float64)
    m, k = left.shape
    n = right.shape[0]
    out = np.empty((m, n))
    stats = (C.c_uint64 * 4)()
    err = fn(left.ctypes.data_as(DP), right.ctypes.data_as(DP), m, n, k,
             policy, out.ctypes.data_as(DP), stats)
    if err:
        raise RuntimeError(err.decode())
    return out, int(stats[0])


def measured(fn, code, molecule):
    products = []
    def dot(a, b):
        start = perf_counter_ns()
        c, chosen = product(fn, a, b, code)
        products.append((a, b, c, chosen, (perf_counter_ns()-start)/1e6))
        return c

    original = dfmp2.emp2_rhf
    modified = FunctionType(original.__code__, dict(original.__globals__, lib=MolecularLibrary(dot)),
                            original.__name__, original.__defaults__, original.__closure__)
    context = patch.object(dfmp2, "emp2_rhf", modified) if fn is not None else nullcontext()
    with context:
        start = perf_counter_ns()
        mol = gto.M(atom=GEOMETRY[molecule],
                    unit="Angstrom", basis="cc-pvdz", spin=0, charge=0, verbose=0)
        hf = scf.RHF(mol)
        hf.conv_tol = 1e-10
        hf.kernel()
        if not hf.converged:
            raise RuntimeError("RHF did not converge")
        mid = perf_counter_ns()
        mp = dfmp2.DFRMP2(hf)
        mp.kernel()
        energies = np.array([hf.e_tot, mp.e_corr, hf.e_tot+mp.e_corr], dtype=np.float64)
        end = perf_counter_ns()
        mp.delete()
    if (fn is not None and len(products) != 15) or not np.isfinite(energies).all():
        raise RuntimeError("incomplete molecular energy workflow")
    return products, energies, (end-start)/1e6, (end-mid)/1e6, hf.mo_energy.copy(), hf.mo_occ.copy()


def write_row(handle, writer, row):
    if writer is None:
        writer = csv.DictWriter(handle, fieldnames=row)
        writer.writeheader()
    writer.writerow(row)
    handle.flush()
    return writer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lib", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--molecule", choices=GEOMETRY, default="water")
    args = parser.parse_args()
    dest = args.output
    dest.mkdir(parents=True, exist_ok=True)
    fn = C.CDLL(str(args.lib.resolve())).run_certified
    fn.argtypes = [DP, DP, C.c_int, C.c_int, C.c_int, C.c_int, DP, C.POINTER(C.c_uint64)]
    fn.restype = C.c_char_p
    lib.num_threads(1)
    rng = random.Random(20261204)
    gold = {}
    with threadpool_limits(limits=1), (dest/"timings.csv").open("w") as times, (dest/"calls.csv").open("w") as calls:
        env = dict(pyscf=pyscf.__version__, numpy=np.__version__, scipy=scipy.__version__,
                   h5py=h5py.__version__, blas=threadpool_info(), seed=20261204,
                   gpu_lib_sha256=hashlib.sha256(args.lib.read_bytes()).hexdigest(),
                   molecule=args.molecule, atoms_angstrom=GEOMETRY[args.molecule], basis="cc-pvdz")
        (dest/"environment.json").write_text(json.dumps(env, indent=2))
        timer = caller = None
        for rep in range(8):
            order = list(POLICIES)
            if rep:
                rng.shuffle(order)
            for position, method in enumerate(order):
                prods, energy, wall, mp2_time, orbitals, occupations = measured(fn, POLICIES[method], args.molecule)
                fields = dict(case=f"{args.molecule.title()}-DFMP2", round=rep, position=position, method=method)
                if not gold:
                    for idx, (a, b, c, _, _) in enumerate(prods):
                        for label, array in (("a",a),("b",b),("c",c)):
                            gold[f"{label}{idx}"] = array.copy()
                    gold["energies"] = energy.copy()
                    gold["mo_energy"] = orbitals
                    gold["mo_occ"] = occupations
                    np.savez_compressed(dest/"reference.npz", **gold)
                for idx,(a,b,c,chosen,elapsed) in enumerate(prods):
                    for label, array in (("a",a),("b",b),("c",c)):
                        np.testing.assert_array_equal(array.view(np.uint64), gold[f"{label}{idx}"].view(np.uint64))
                    caller = write_row(calls,caller,dict(**fields,call=idx,m=a.shape[0],k=a.shape[1],n=b.shape[1],
                        chosen=chosen,product_ms=elapsed,compared=c.size,differences=0))
                np.testing.assert_array_equal(energy.view(np.uint64), gold["energies"].view(np.uint64))
                timer = write_row(times,timer,dict(**fields,total_ms=wall,mp2_ms=mp2_time,product_ms=sum(p[-1] for p in prods),
                    hf_hex=energy[0].hex(),correlation_hex=energy[1].hex(),total_energy_hex=energy[2].hex(),energy_differences=0))
            print("completed",rep,flush=True)
        if args.molecule == "methane":
            _, native, _, _, _, _ = measured(None, None, args.molecule)
            (dest/"native-energy.json").write_text(json.dumps(
                dict(cpu_native_hex=[x.hex() for x in native],
                     certified_hex=[x.hex() for x in gold["energies"]],
                     differences_hartree=(gold["energies"]-native).tolist()), indent=2))


if __name__ == "__main__":
    main()
