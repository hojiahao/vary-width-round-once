"""Test the mathematical contract of C-XSC LinSolve's observed matrix certificates."""
import argparse
import csv
import random
from fractions import Fraction
from math import inf, nextafter
from pathlib import Path
import struct
import sys

def ratios(xs):
    out=[]
    for x in xs:
        value, den = x.as_integer_ratio()
        out.append((value,den.bit_length()-1))
    return out

def exact_dot(a,b):
    terms=[(v*w,i+j) for (v,i),(w,j) in zip(a,b)]
    shift=max(x[1] for x in terms)
    return Fraction(sum(v << (shift-s) for v,s in terms),1<<shift)

def enclose(q):
    mid=float(q)
    if mid<q: return mid,nextafter(mid,inf)
    if mid>q: return nextafter(mid,-inf),mid
    return mid,mid

ap=argparse.ArgumentParser()
ap.add_argument("paths",nargs="+",type=Path)
ap.add_argument("--sample",type=int,default=0)
args=ap.parse_args()

writer=csv.writer(sys.stdout,lineterminator='\n')
writer.writerow(['case','entries','application_enclosure_mismatch','diagonal_nonzero_residual','diagonal_lost_to_zero_after_rounding_product','diagonal_two_step_outside_app_interval','max_abs_nonzero_diagonal_missed'])
for arg in args.paths:
    p=Path(arg)
    with p.open('rb') as f:
        m,n,k=struct.unpack('<3I',f.read(12))
        unpack=struct.Struct(f'<{k}d')
        a=[ratios(unpack.unpack(f.read(unpack.size))) for i in range(m)]
        b=[ratios(unpack.unpack(f.read(unpack.size))) for j in range(n)]
        if f.read(): raise ValueError('trailing data')
    bounds=list(struct.iter_unpack('<dd',p.with_suffix('.endpoints').read_bytes()))
    if len(bounds)!=m*n: raise ValueError('missing application endpoints')
    errors=lost=outside=nd=0
    max_abs=0.
    seen=0
    selected=set(range(0,m*n,n+1))
    if args.sample:
        if args.sample < m or args.sample > m*n: raise ValueError("sample must cover diagonal")
        gen=random.Random(313122+m)
        while len(selected)<args.sample: selected.add(gen.randrange(m*n))
    for i,ai in enumerate(a):
        for j,bj in enumerate(b):
            if args.sample and i*n+j not in selected: continue
            seen+=1
            q=exact_dot(ai,bj)
            residual=(i==j)-q
            lo,hi=bounds[i*n+j]
            errors+=enclose(residual)!=(lo,hi)
            if i==j and residual:
                nd+=1
                two_step=1.-float(q)
                if two_step==0.:
                    lost+=1
                    max_abs=max(max_abs,abs(float(residual)))
                outside+=not (lo<=two_step<=hi)
    writer.writerow([p.stem,seen,errors,nd,lost,outside,max_abs])
    if errors: raise ValueError(f'{errors} certificate errors')
