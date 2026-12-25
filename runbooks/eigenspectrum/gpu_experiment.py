"""Paired ELSES trials. See gpu-protocol.md for scope, build flags and audit."""
import argparse
import csv
import ctypes as C
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import scipy
from scipy.io import mmread

from experiment import D, I, DP, IP, dp, ip, enclose, out, sha, gemm


class Csr(C.Structure):
    _fields_ = [('starts', IP), ('indices', IP), ('values', DP)]

    @classmethod
    def from_matrix(cls, matrix):
        return cls(ip(matrix.indptr), ip(matrix.indices), dp(matrix.data))


def read_input(name):
    matrix = mmread(D / name).tocsr()
    matrix.sum_duplicates()
    matrix.sort_indices()
    matrix.indices = matrix.indices.astype(np.int32)
    matrix.indptr = matrix.indptr.astype(np.int32)
    if not np.isfinite(matrix.data).all() or (matrix != matrix.T).nnz:
        raise ValueError(f'{name}: expected finite symmetric input')
    return matrix


def same(name, reference, actual):
    differences = np.count_nonzero(reference.view(np.uint64) != actual.view(np.uint64))
    if differences:
        raise ArithmeticError(f'{name}: {differences} differences among {actual.size} values')


def audit_cpu(case, a, b, summary, matrices):
    """Use the GPU eigenvectors so solver roundoff cannot mask verifier errors."""
    xt, bt, rt, gp, rp = matrices
    x = np.ascontiguousarray(xt.T)
    val = summary[0]
    n = len(val)
    alo, ahi = enclose(a, x)
    blo, bhi = enclose(b, x)
    rlo, rhi = np.empty_like(x), np.empty_like(x)
    be, re, g, r, lo, hi, radii = np.empty((7, n))
    args = (val, alo, ahi, blo, bhi, rlo, rhi, be, re)
    if out.residual_enclosure(n, *map(dp, args)):
        raise ArithmeticError('host residual enclosure failed')
    same('BX lower endpoints', blo, bt.T)
    same('residual lower endpoints', rlo, rt.T)
    for name, right, product, errors, bounds, identity in (
        ('orthogonality', blo, gp, be, g, 1), ('residual', rlo, rp, re, r, 0)
    ):
        reference, _ = gemm(xt, right, 0)
        same(name, reference, product)
        if out.bound_rows(n, dp(xt), dp(reference), dp(errors), identity, dp(bounds)):
            raise ArithmeticError('host row bound failed')
    if out.endpoints(n, *map(dp, (val, g, r, lo, hi, radii))):
        raise ArithmeticError('host certificate failed')
    same('outward bounds', np.array([be, re, g, r, lo, hi, radii]), summary[1:])

    # Keep the same witness format as the independent rational audit in audit.py.
    np.save(D / (case+'-eigenvectors.npy'), x, allow_pickle=False)
    np.savez(D / (case+'-endpoints.npz'), values=val, lower=lo, upper=hi, radii=radii,
             g=g, r=r, berr=be, rerr=re)
    checks = dict(x=sha(x), blo=sha(blo), rlo=sha(rlo), gproduct=sha(gp), rproduct=sha(rp))
    (D / (case+'-operands.json')).write_text(json.dumps(checks, indent=2))
    rng = np.random.default_rng(381868)
    coords = [(i*n//10, j*n//10) for i in range(10) for j in range(10)]
    coords.extend(map(tuple, rng.integers(0, n, size=(128, 2))))
    with (D / (case+'-witness.csv')).open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(('i','j','axlo','axhi','bxlo','bxhi','rlo','rhi','gproduct','rproduct'))
        for i, j in dict.fromkeys(coords):
            writer.writerow((i, j, *[v[i,j].hex() for v in (alo, ahi, blo, bhi, rlo, rhi, gp, rp)]))


def run(case, rounds):
    solve = C.CDLL(str(D/'libeigen.so')).gpu_eigensystem
    solve.argtypes = [I, Csr, Csr, I, DP, DP, IP, DP]
    solve.restype = C.c_char_p
    a, b = (read_input(f'ELSES_MATRIX_{case}_{side}.mtx') for side in 'AB')
    if a.shape != b.shape:
        raise ValueError('input shapes differ')
    n = a.shape[0]
    views = (Csr.from_matrix(a), Csr.from_matrix(b))
    summary, times = np.empty((8, n)), np.empty(5)
    plans = np.empty(2, dtype=np.int32)
    matrices = np.empty((5, n, n))
    methods = {'uniform': 0, 'group32': 32, 'auto-joint': -5}
    rng = np.random.default_rng(81751)
    gold = None
    with (D / (case+'-gpu-timings.csv')).open('x', newline='') as f:
        for rep in range(rounds+1):
            order = rng.permutation(list(methods)) if rep else list(methods)
            for pos, name in enumerate(order):
                err = solve(n, *views, methods[name], dp(summary), dp(times), ip(plans), dp(matrices))
                if err:
                    raise RuntimeError(err.decode())
                val, _, _, g, _, lo, hi, radii = summary
                if (not np.isfinite(summary).all() or np.max(g) >= 1 or np.any(summary[1:5] < 0)
                        or np.any(lo > val) or np.any(hi < val) or np.any(np.diff(val) < 0)):
                    raise ArithmeticError('invalid enclosure')
                hashes = {'certificate': sha(summary), 'vectors': sha(matrices[0]),
                          'product1': sha(matrices[3]), 'product2': sha(matrices[4])}
                if gold is None:
                    audit_cpu(case, a, b, summary, matrices)
                    gold = hashes
                if hashes != gold:
                    raise ArithmeticError(f'{case} {rep} {name}: eigenvectors, products or certificate differ')
                row = dict(case=case, round=rep, position=pos, method=name, total_ms=times[4],
                           solve_ms=times[0], verify_ms=times[4]-times[0], sparse_ms=times[1]-times[0],
                           product1_ms=times[2]-times[1], product2_ms=times[3]-times[2],
                           bound_ms=times[4]-times[3], chosen1=plans[0], chosen2=plans[1],
                           disjoint_gaps=np.count_nonzero(lo[1:]>hi[:-1]), max_radius=np.max(radii),
                           g_norm_bound=np.max(g), **hashes)
                if rep == 0 and pos == 0:
                    writer = csv.DictWriter(f, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                print(case, rep, name, round(times[4], 3), 'ms', plans.tolist(), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('case', choices=['PPE354', 'PPE3594'])
    parser.add_argument('--rounds', type=int, default=7)
    args = parser.parse_args()
    if args.rounds <= 0 or not __debug__:
        parser.error('use positive measured rounds and enable Python assertions')
    model = Path(os.environ['OZAKI_TIME_MODEL'])
    files = [model, D/'libeigen.so', D/'libcertified.so', D/'outward.so', D/'gpu_experiment.py',
             D/'gpu_eigensystem.cu', D/'scientific-inputs.json']
    env = dict(numpy=np.__version__, scipy=scipy.__version__, shuffle_seed=81751,
               hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    with (D / (args.case+'-gpu-environment.json')).open('x') as stream:
        json.dump(env, stream, indent=2)
    run(args.case, args.rounds)
