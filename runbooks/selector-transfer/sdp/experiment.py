"""Blind, solver-to-certificate SDPLIB application. See PROTOCOL.md."""
import argparse
import csv
import ctypes as ct
from decimal import Decimal
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import shutil
import subprocess
import tempfile
import time

import numpy as np
from threadpoolctl import threadpool_info

INPUTS = {
    'mcp100': 'a33665823d81f4ba1285272b355cefc2d3307a1f5fb8bb933edee58b3615a9b8',
    'mcp250-1': '13a2871fc670fca6344d7bc22e4a1b259e3df215010ad54f2749f31461882e58',
}
POLICIES = {'uniform': 0, 'group8': 8, 'group32': 32, 'auto-mixed': -2, 'auto-timed': -3}
DP = ct.POINTER(ct.c_double)


def digest(a):
    return hashlib.sha256(a.tobytes(order='C')).hexdigest()


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ms(start, end):
    return (end-start) / 1e6


def load_problem(path):
    """Accept only the preregistered SDPA one-block max-cut constraints."""
    lines = path.read_text().splitlines()
    n = int(lines[0])
    rhs = np.fromstring(lines[3].strip().strip('{}'), sep=',')
    if int(lines[1]) != 1 or int(lines[2]) != n or not np.array_equal(rhs, np.ones(n)):
        raise ValueError('unexpected single PSD block or diagonal constraints')
    cost = np.zeros((n,n))
    constraints = set()
    for line in lines[4:]:
        mat, block, row, col, literal = line.split()
        mat, block, i, j = int(mat), int(block), int(row)-1, int(col)-1
        number = float(literal)
        if Decimal.from_float(number) != Decimal(literal) or block != 1:
            raise ValueError('inexact input or unexpected block')
        if mat == 0:
            cost[i,j] = cost[j,i] = number
        elif mat == i+1 and i == j and number == 1.0 and mat not in constraints:
            constraints.add(mat)
        else:
            raise ValueError('noncanonical constraint')
    if constraints != set(range(1,n+1)):
        raise ValueError('missing diagonal constraints')
    return cost


def factors(solution_path, cost):
    lines = solution_path.read_text().splitlines()
    y = np.fromstring(lines[0], sep=' ')
    n = len(y)
    if cost.shape != (n,n):
        raise ValueError('unexpected solution dimension')
    x = np.zeros((n,n))
    for line in lines[1:]:
        if line.startswith('2 '):
            _, _, i, j, value = line.split()
            i, j = int(i)-1, int(j)-1
            x[i,j] = x[j,i] = float(value)
    eigenvalues, v = np.linalg.eigh(x)
    h = v * np.sqrt(np.maximum(eigenvalues, 0.0))
    h *= ((1.-2.**-40)/np.linalg.norm(h,axis=1))[:,None]
    slack = np.diag(y)-cost
    pad = (2.**-36)*max(1.0,np.linalg.norm(slack,ord=np.inf))
    shift = max(0.0, -np.linalg.eigvalsh(slack)[0]) + pad
    shifted = slack.copy()
    shifted[np.diag_indices(n)] += shift
    ell = np.linalg.cholesky(shifted)
    return y, np.ascontiguousarray(h), np.ascontiguousarray(ell)


def exact_gram(a):
    """Integer dot products on exact dyadic lifts, rounded once by Fraction."""
    powers, rows = [], []
    for row in a:
        ratios = [float(x).as_integer_ratio() for x in row]
        d = max(den.bit_length()-1 for _,den in ratios)
        powers.append(d)
        rows.append([num << (d-den.bit_length()+1) for num,den in ratios])
    matrix = np.array(rows, dtype=object)
    output = matrix @ matrix.T
    rounded = np.empty(a.shape)
    for i in range(len(a)):
        for j in range(i+1):
            rounded[i,j] = rounded[j,i] = float(Fraction(output[i,j], 1<<(powers[i]+powers[j])))
    return rounded


class Backend:
    def __init__(self, path):
        self.fn = ct.CDLL(str(path.resolve())).run_certified
        self.fn.argtypes = [DP,DP,ct.c_int,ct.c_int,ct.c_int,ct.c_int,DP,ct.POINTER(ct.c_uint64)]
        self.fn.restype = ct.c_char_p

    def gram(self, a, policy):
        n, k = a.shape
        output = np.empty((n,n))
        stats = (ct.c_uint64 * 4)()
        error = self.fn(a.ctypes.data_as(DP), a.ctypes.data_as(DP), n,n,k,policy,
                        output.ctypes.data_as(DP),stats)
        if error:
            raise RuntimeError(error.decode())
        return output, int(stats[0])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ['data','csdp','certificate','output']:
        p.add_argument('--'+key,required=True,type=Path)
    p.add_argument('--lib',type=Path)
    p.add_argument('--case',choices=INPUTS,required=True)
    p.add_argument('--rounds',default=7,type=int)
    p.add_argument('--seed',default=3060405,type=int)
    args = p.parse_args()
    path = (args.data/(args.case+'.dat-s')).resolve()
    if file_hash(path) != INPUTS[args.case]:
        raise ValueError('unexpected input SHA-256')
    cost = load_problem(path)
    out = args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    shutil.copy2(path,out/path.name)
    lib = Backend(args.lib) if args.lib else None
    cert = ct.CDLL(str(args.certificate.resolve())).enclose_maxcut_sdp
    cert.argtypes = [ct.c_int] + [DP]*5
    cert.restype = ct.c_int
    methods = POLICIES if lib else {'exact-cpu-smoke':None}
    rounds = args.rounds if lib else 0
    meta = dict(case=args.case,seed=args.seed,rounds=rounds,python=platform.python_version(),
                numpy=np.__version__,blas=threadpool_info(),csdp_sha256=file_hash(args.csdp),
                input_sha256=file_hash(path),certificate_sha256=file_hash(args.certificate),
                program_sha256=file_hash(Path(__file__)),method_codes=methods,
                gpu_library_sha256=file_hash(args.lib) if lib else None,
                protocol_sha256=file_hash(Path(__file__).with_name('PROTOCOL.md')),
                environment={k:os.getenv(k) for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']})
    (out/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    rng = random.Random(args.seed)
    reference = {}
    with tempfile.TemporaryDirectory(dir=out) as temp, (out/'timings.csv').open('x',newline='') as f:
        temp = Path(temp)
        sol = temp/'solution.sol'
        writer = None
        for rep in range(rounds+1):
            order = list(methods)
            if rep:
                rng.shuffle(order)
            for position,name in enumerate(order):
                start = time.perf_counter_ns()
                csdp = subprocess.run([str(args.csdp.resolve()),str(path),str(sol)],cwd=temp,
                                      check=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
                solved = time.perf_counter_ns()
                y,h,ell = factors(sol,cost)
                ready = time.perf_counter_ns()
                products, selected, times = [], [], []
                for a in (h,ell):
                    begin = time.perf_counter_ns()
                    g, chosen = lib.gram(a,methods[name]) if lib else (exact_gram(a),-99)
                    end = time.perf_counter_ns()
                    products.append(g)
                    selected.append(chosen)
                    times.append(ms(begin,end))
                bounds = np.empty(3)
                status = cert(len(y),*(z.ctypes.data_as(DP) for z in (cost,y,*products,bounds)))
                if status:
                    raise RuntimeError(f'certificate failed with code {status}')
                lo,hi,norm = map(float,bounds)
                gap = (hi-lo)/max(1.0,abs(lo),abs(hi))
                if gap >= 1e-3:
                    raise RuntimeError(f'enclosure relative gap {gap} too wide')
                stop = time.perf_counter_ns()
                row = dict(case=args.case,round=rep,position=position,method=name,
                           solve_ms=ms(start,solved),prepare_ms=ms(solved,ready),
                           primal_product_ms=times[0],dual_product_ms=times[1],product_ms=sum(times),
                           enclosure_ms=ms(end,stop),total_ms=ms(start,stop),
                           chosen_primal=selected[0],chosen_dual=selected[1],
                           lower=lo,upper=hi,absolute_gap=hi-lo,relative_gap=gap,dual_residual_norm=norm)
                if not reference:
                    (out/'solver.log').write_bytes(csdp.stdout)
                    shutil.copy2(sol,out/'solver.sol')
                    np.save(out/'primal-factor.npy',h)
                    np.save(out/'dual-factor.npy',ell)
                    np.save(out/'dual-y.npy',y)
                    for key,z in [('primal',h),('dual',ell)]:
                        reference[key] = exact_gram(z) if lib else products[0 if key=='primal' else 1]
                        np.save(out/(key+'-exact.npy'),reference[key])
                    reference['bounds'] = bounds.copy()
                for key,z in zip(('primal','dual','bounds'),(*products,bounds)):
                    diff = int(np.count_nonzero(z.view(np.uint64)!=reference[key].view(np.uint64)))
                    row[key+'_differences'] = diff
                    row[key+'_compared'] = z.size
                    row[key+'_sha256'] = digest(z)
                    if diff:
                        raise RuntimeError(f'{key} differs in {diff} words')
                if writer is None:
                    writer = csv.DictWriter(f,fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                print(args.case,rep,name,round(row['total_ms'],3),selected,lo,hi,flush=True)


if __name__ == '__main__':
    main()
