"""Independent exact binary-rational reference for always-outward I - R A."""
from array import array
from fractions import Fraction
from functools import lru_cache
import importlib.util
from math import inf, isinf, nextafter
from pathlib import Path
import struct
import sys

base=Path(__file__).resolve().parent.parent
spec=importlib.util.spec_from_file_location("edges",base/"correctness"/"make_rounding_inputs.py")
edge=importlib.util.module_from_spec(spec);spec.loader.exec_module(edge)
out=Path(sys.argv[1]);out.mkdir(exist_ok=True,parents=True)
def outward(q):
    if not q: return -0.0,0.0
    nearest=edge.rounded(q)
    if isinf(nearest):
        return (sys.float_info.max, inf) if nearest>0 else (-inf,-sys.float_info.max)
    if Fraction(nearest)<q: return nearest,nextafter(nearest,inf)
    if Fraction(nearest)>q: return nextafter(nearest,-inf),nearest
    return nearest,nearest
@lru_cache(maxsize=None)
def endpoints(a,b,diagonal):
    x=Fraction(int(diagonal))-sum(Fraction(v)*Fraction(w) for v,w in zip(a,b))
    return outward(x)
for n,extreme in [(97,True),(513,False)]:
    k=n
    stem=out/f'fraction_{n}'
    rows=[edge.row(i,extreme) for i in range(n)]
    cols=[edge.col(j,extreme) for j in range(n)]
    with stem.with_suffix('.operands').open('wb') as f:
        f.write(struct.pack('<3I',n,n,k))
        for vec in rows+cols:
            x=array('d',[0])*k
            for loc,v in zip([0,k-1,k//2,1,k-2],vec):x[loc]=v
            if sys.byteorder!='little':x.byteswap()
            x.tofile(f)
    with stem.with_suffix('.endpoints').open('wb') as f:
        for i,a in enumerate(rows):
            row=array('d')
            for j,b in enumerate(cols):row.extend(endpoints(a,b,i==j))
            if sys.byteorder!='little':row.byteswap()
            row.tofile(f)
    print(stem,n*n)
