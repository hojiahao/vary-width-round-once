"""Test the exported ABI and all five dispatch paths against exact rational products."""
import ctypes as C
from fractions import Fraction
import os
from pathlib import Path
import struct
import sys

dp = C.POINTER(C.c_double)
fn = C.CDLL(str(Path(sys.argv[1]).resolve())).run_certified
fn.argtypes = [dp, dp, C.c_int, C.c_int, C.c_int, C.c_int, dp, C.POINTER(C.c_uint64)]
fn.restype = C.c_char_p
a = [[1., 2., 3.],[2.**-300, 0., -1.], [0., 0., 0.]]
bt = [[1., -0.25, 2.**-300], [2.**-200, 1., -3.]]
m, n, k = len(a), len(bt), len(a[0])
def storage(rows):
    vals = [x for row in rows for x in row]
    return (C.c_double * len(vals))(*vals)
want = b"".join(struct.pack("=d", float(sum(Fraction(x)*Fraction(y)
                      for x,y in zip(row,col)))) for row in a for col in bt)
for method in [0,8,32,-2,-3] + ([-4] if "--adaptive" in sys.argv[2:] else []):
    out, chosen = (C.c_double * (m*n))(), (C.c_uint64 * 4)()
    error = fn(storage(a), storage(bt), m,n,k, method, out, chosen)
    if error: raise RuntimeError(error.decode())
    if bytes(out) != want: raise ValueError(f"incorrect output for {method}")
    print(f"method={method} selected={chosen[0]} exact_outputs={m*n}")
