"""Inputs and independent full-product audit for scientific matrix products."""
import argparse
import ctypes as ct
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
import ecg


def read_catalog(path):
    # R datasets::quakes, latitude, longitude and hypocentral depth in km.
    data = path / "quakes.csv"
    if sha256(data.read_bytes()).hexdigest() != "d674b6fb1a18dd004d44a987713f8d44b1ebe0a206f18a5f505e169c7f683926":
        raise ValueError("quakes.csv checksum mismatch")
    return np.loadtxt(data, skiprows=1, delimiter=",", usecols=(1, 2, 3)).T


def squared_distances(catalog):
    lat, lon, depth = catalog
    lat, lon = np.deg2rad(lat), np.deg2rad(lon)
    xy = np.cos(lat)
    xyz = np.column_stack((xy * np.cos(lon), xy * np.sin(lon), np.sin(lat)))
    xyz *= (6371.0 - depth)[:, None]
    return cdist(xyz, xyz, "sqeuclidean")


def transition(distances, sigma):
    weights = np.exp(-distances / (2 * sigma**2))
    return weights / weights.sum(axis=1, keepdims=True)


def quakes(path):
    distances = squared_distances(read_catalog(path))
    for sigma in (100, 200):
        kernel = transition(distances, sigma)
        yield f"fiji_{sigma}", kernel, kernel


def cases(path):
    yield from ecg.cases(path)
    yield from quakes(path)
    yield from ecg.cases(path, counts=True)


def digest(a):
    return sha256(a.view(np.uint8)).hexdigest()


def verify(name, a, bt, ref):
    # Cross-check the integer bins and rounding against Python rational arithmetic.
    rng = np.random.default_rng(81173)
    for _ in range(16):
        i = rng.integers(len(a))
        j = rng.integers(len(bt))
        value = sum(Fraction(float(x))*Fraction(float(y)) for x, y in zip(a[i], bt[j]))
        if float(value).hex() != float(ref[i, j]).hex():
            raise ArithmeticError(f"Rational check failed at {name}/{i}/{j}")
    if name.startswith("fiji_"):
        if np.any(ref < 0) or not np.allclose(ref.sum(axis=1), 1, atol=2e-15, rtol=0):
            raise ValueError("Invalid two-step probabilities")
    elif not np.array_equal(ref, ref.T):
        raise ValueError("Asymmetric lag Gram")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    reference = ct.CDLL(str(Path("libaudit.so").resolve())).reference
    reference.argtypes = [ct.c_int]*3 + [ct.c_void_p]*3
    reference.restype = ct.c_int
    metadata = {}
    for name, a, b in cases(args.inputs):
        bt = np.ascontiguousarray(b.T)
        m, k = a.shape
        n = len(bt)
        if any(x.dtype != np.float64 or not x.flags.c_contiguous or
               not np.isfinite(x).all() for x in (a, bt)) or bt.shape[1] != k:
            raise ValueError(name)
        ref = np.empty((m, n))
        if reference(m, n, k, a.ctypes.data, bt.ctypes.data, ref.ctypes.data):
            raise ArithmeticError("Exact audit failed")
        verify(name, a, bt, ref)
        np.savez(args.output / name, a=a, bt=bt, ref=ref)
        metadata[name] = dict(m=m, n=n, k=k, left=digest(a), transposed_right=digest(bt),
                              reference=digest(ref), outputs=m*n)
        print(name, m*n, digest(ref), flush=True)
    (args.output / "inputs.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
