"""Capture actual DotProduct calls from the three-fold diabetes GP control."""
import argparse
import struct
from fractions import Fraction
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch
from contextlib import nullcontext

import numpy as np
import sklearn.gaussian_process.kernels as kernels
from sklearn.datasets import load_diabetes
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import DotProduct
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
class KernelNumpy:
    """Only the kernel module sees this proxy. Scipy, sklearn solvers and NumPy stay native."""
    def __init__(self, inner):
        self.inner = inner

    def __getattr__(self, name):
        return getattr(np, name)


def fit_predict(data, observer=None):
    xt, xv, y = data
    model = GaussianProcessRegressor(kernel=DotProduct(1.0, "fixed"), alpha=1.0,
                                     optimizer=None, normalize_y=True)
    context = patch.object(kernels, "np", KernelNumpy(observer)) if observer else nullcontext()
    with context:
        start = perf_counter_ns()
        model.fit(xt, y)
        predicted = model.predict(xv)
        elapsed = perf_counter_ns() - start
    return predicted, elapsed


def witness_bits(a, b):
    dot = sum(Fraction(float(x)) * Fraction(float(y)) for x, y in zip(a, b, strict=True))
    return struct.unpack("<Q", struct.pack("<d", float(dot)))[0]


def capture(output):
    output.mkdir(exist_ok=False,parents=True)
    x, y = load_diabetes(return_X_y=True, scaled=False)
    for index,(train,test) in enumerate(KFold(3,shuffle=True,random_state=20261204).split(x)):
        scaler = StandardScaler().fit(x[train])
        data = scaler.transform(x[train]), scaler.transform(x[test]), y[train]
        calls=[]
        def record(a, b):
            result = np.inner(a, b)
            i = len(calls)
            case = f"fold{index}-call{i}"
            m, k = a.shape
            n = b.shape[0]
            generator = np.random.default_rng(20261204 + index * 10 + i)
            indices = np.sort(generator.choice(m*n, size=128, replace=False))
            with (output / f"{case}.bin").open("wb") as f:
                f.write(struct.pack("<4I", m, n, k, len(indices)))
                f.write(a.astype("<f8", copy=False).tobytes())
                f.write(b.astype("<f8", copy=False).tobytes())
                for coord in indices:
                    r, c = divmod(int(coord), n)
                    f.write(struct.pack("<2Q", int(coord), witness_bits(a[r], b[c])))
            calls.append(case)
            return result

        pred, _ = fit_predict(data, record)
        native, _ = fit_predict(data)
        np.testing.assert_array_equal(pred.view("u8"), native.view("u8"))
        if len(calls) != 3:
            raise ValueError("expected three calls from sklearn DotProduct")

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    capture(parser.parse_args().output)
