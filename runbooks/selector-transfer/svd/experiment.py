"""Paired complete thin-SVD and outward singular-value interval verification."""
import argparse
import csv
import ctypes
import hashlib
import json
import os
import platform
import sys
from fractions import Fraction
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import scipy
from scipy.io import mmread
from scipy.linalg import svd
from threadpoolctl import threadpool_info, threadpool_limits

HERE = Path(__file__).resolve().parent
HASHES = {
    "well1033": "5489ac8433eb94f98e9f452c0501eb62df545070749e45636cdaf701df5f3444",
    "illc1033": "198613a53f044d83c996b5d81d12ad8aa7625e6e6e58d96c42d25a533bf48e61",
}
DOUBLE = ctypes.POINTER(ctypes.c_double)


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ptr(x):
    assert x.dtype == np.float64 and x.flags.c_contiguous
    return x.ctypes.data_as(DOUBLE)


def load_backend(path):
    fn = ctypes.CDLL(str(path.resolve())).run_certified
    fn.restype = ctypes.c_char_p
    fn.argtypes = [DOUBLE, DOUBLE] + [ctypes.c_int] * 4 + [DOUBLE, ctypes.POINTER(ctypes.c_uint64)]
    return fn


def product(fn, a, b, policy):
    a, bt = np.ascontiguousarray(a), np.ascontiguousarray(b.T)
    m, k = a.shape
    n, kb = bt.shape
    assert k == kb
    out = np.empty((m, n))
    stats = (ctypes.c_uint64 * 4)()
    error = fn(ptr(a), ptr(bt), m, n, k, policy, ptr(out), stats)
    if error:
        raise RuntimeError(error.decode())
    return out, int(stats[0])


def elapsed(t0, t1):
    return (t1 - t0) / 1e6


def run_once(matrix, policy, multiply, certify):
    start = perf_counter_ns()
    a = matrix.toarray(order="C")
    copied = perf_counter_ns()
    u, s, vt = svd(a, full_matrices=False, lapack_driver="gesdd", check_finite=False)
    if not np.isfinite(s).all() or np.any(s < 0) or np.any(np.diff(s) > 0):
        raise ArithmeticError("Invalid LAPACK singular values")
    solved = perf_counter_ns()
    gu, pu = product(multiply, u.T, u, policy)
    stage1 = perf_counter_ns()
    gv, pv = product(multiply, vt, vt.T, policy)
    stage2 = perf_counter_ns()
    us = np.ascontiguousarray(u * s)
    scaled = perf_counter_ns()
    recon, pr = product(multiply, us, vt, policy)
    stage3 = perf_counter_ns()
    lower, upper, bounds = np.empty_like(s), np.empty_like(s), np.empty(5)
    code = certify(*a.shape, *(ptr(z) for z in (a, s, us, gu, gv, recon, lower, upper, bounds)))
    if code or not np.isfinite(upper).all() or not np.all((lower <= s) & (s <= upper)):
        raise ArithmeticError(f"Failed singular-value verification, code {code}")
    stop = perf_counter_ns()
    p1, p2, p3 = elapsed(solved, stage1), elapsed(stage1, stage2), elapsed(scaled, stage3)
    row = dict(total_ms=elapsed(start, stop), densify_ms=elapsed(start, copied),
               solve_ms=elapsed(copied, solved), product1_ms=p1, product2_ms=p2,
               product3_ms=p3, products_ms=p1+p2+p3, scale_ms=elapsed(stage2, scaled),
               enclosure_ms=elapsed(stage3, stop), chosen1=pu, chosen2=pv, chosen3=pr,
               gram_u_bound=bounds[0], gram_v_bound=bounds[1], resid_bound=bounds[2],
               scale_bound=bounds[3], singular_radius=bounds[4])
    values = dict(u=u, s=s, vt=vt, us=us, product1=gu, product2=gv, product3=recon,
                  lower=lower, upper=upper)
    return row, values


def independent_check(factors, matrix):
    # Both fraction accumulation and float conversion are independent of CUDA.
    rng = np.random.default_rng(825421)
    report = {}
    for a, b, key in ((factors["u"].T, factors["u"], "product1"),
                      (factors["vt"], factors["vt"].T, "product2"),
                      (factors["us"], factors["vt"], "product3")):
        expected_matrix = factors[key]
        coords = {(0, 0), (a.shape[0] - 1, b.shape[1] - 1)}
        coords.update((int(rng.integers(a.shape[0])), int(rng.integers(b.shape[1])))
                      for _ in range(30))
        checks = []
        for i, j in sorted(coords):
            exact = sum(Fraction(float(x)) * Fraction(float(y)) for x, y in zip(a[i], b[:, j]))
            rounded = float(exact)
            actual = float(expected_matrix[i, j])
            check = dict(i=i, j=j, exact_rounded=rounded.hex(), observed=actual.hex())
            if check["exact_rounded"] != check["observed"]:
                raise ArithmeticError(f"{key} reference mismatch {check}")
            checks.append(check)
        report[key] = checks
    second = svd(matrix.toarray(), compute_uv=False, lapack_driver="gesvd")
    inside = (factors["lower"] <= second) & (second <= factors["upper"])
    if not inside.all():
        raise ArithmeticError("Second LAPACK driver outside the certified range")
    report["second_driver"] = dict(driver="gesvd", inside=int(inside.sum()), count=int(second.size),
                                    max_difference=float(np.max(abs(second-factors["s"]))))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lib", type=Path, required=True)
    parser.add_argument("--cert", type=Path, required=True)
    parser.add_argument("--new-id", type=int, default=-3)
    parser.add_argument("--threads", type=int, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    multiply = load_backend(args.lib)
    certify = ctypes.CDLL(str(args.cert.resolve())).svd_enclose
    certify.argtypes = [ctypes.c_int] * 2 + [DOUBLE] * 9
    certify.restype = ctypes.c_int
    methods = dict(uniform=0, group8=8, group32=32, old_auto=-2, new_auto=args.new_id)
    with threadpool_limits(limits=args.threads):
        env = dict(threads=threadpool_info(), python=sys.version, platform=platform.platform(),
                   numpy=np.__version__, scipy=scipy.__version__, command=sys.argv, methods=methods,
                   source={f.name: file_sha(f) for f in (Path(__file__), args.lib, args.cert,
                                                          HERE/"PROTOCOL.md", HERE/"certificate.cpp")},
                   relevant_env={k:v for k,v in os.environ.items()
                                 if k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                          "OZAKI_TIME_MODEL")})
        (args.out/"environment.json").write_text(json.dumps(env, indent=2))
        for case, checksum in HASHES.items():
            input_path = args.data/f"{case}.mtx.gz"
            if file_sha(input_path) != checksum:
                raise ValueError(f"Input checksum mismatch for {case}")
            matrix = mmread(input_path).tocsr()
            rng = np.random.default_rng(30604)
            ref = None
            with (args.out/f"{case}-timings.csv").open("x", newline="") as output:
                writer = None
                for round_id in range(8):
                    order = list(methods) if round_id == 0 else rng.permutation(list(methods))
                    for position, name in enumerate(order):
                        row, values = run_once(matrix, methods[name], multiply, certify)
                        if ref is None:
                            ref = values
                            np.savez_compressed(args.out/f"{case}-reference.npz", **ref)
                        for key in ("product1", "product2", "product3", "lower", "upper"):
                            row[key+"_compared"] = values[key].size
                            mismatches = np.count_nonzero(values[key].view(np.uint64) != ref[key].view(np.uint64))
                            row[key+"_mismatches"] = int(mismatches)
                            if mismatches:
                                raise ArithmeticError(f"{case}/{name} differing {key} bits")
                        row = dict(case=case, round=round_id, position=position, method=name, **row)
                        if writer is None:
                            writer = csv.DictWriter(output, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                        output.flush()
                    print(case, "round", round_id, "complete", flush=True)
            audit = independent_check(ref, matrix)
            (args.out/f"{case}-audit.json").write_text(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
