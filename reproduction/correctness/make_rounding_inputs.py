"""All-coordinate independent rational oracle for adversarial binary64 matrix products."""
from array import array
from collections import Counter
import csv
from fractions import Fraction
from functools import lru_cache
from math import copysign, inf, isfinite, ldexp, nextafter
from pathlib import Path
import struct
import sys

def bits(value):
    return struct.unpack('<Q',struct.pack('<d',value))[0]

def rounded(value):
    try:
        return float(value)
    except OverflowError:
        return -inf if value < 0 else inf

@lru_cache(maxsize=None)
def dot_ref(row,col):
    terms=[Fraction(x)*Fraction(y) for x,y in zip(row,col)]
    q=sum(terms,Fraction())
    value=rounded(q)
    flags=set()
    if max(map(abs,terms)) > (1<<40)*abs(q): flags.add('strong_cancellation')
    if not isfinite(value): flags.add('rounded_overflow')
    if value==0 and q!=0: flags.add('signed_underflow_to_zero')
    if 0<abs(value)<sys.float_info.min: flags.add('subnormal_result')
    if q==0: flags.add('exact_zero')
    if isfinite(value) and Fraction(value)!=q:
        adjacent=nextafter(value, inf if Fraction(value)<q else -inf)
        if isfinite(adjacent):
            lower,higher=sorted([Fraction(adjacent),Fraction(value)])
            midpoint=(lower+higher)/2
            if midpoint==q:
                flags.add('halfway_lower_even' if bits(float(lower))%2==0 else 'halfway_upper_even')
            elif abs(q-midpoint) < (higher-lower)/128:
                flags.add('near_halfway_above' if q>midpoint else 'near_halfway_below')
    return bits(value),frozenset(flags)

def row(i,extreme):
    if extreme and i%5==0:
        profile=(0.5,0.5,ldexp(1.,-52),32.,-32.)
    else:
        x=ldexp(1.,68) if i%17==0 else 1.
        profile=(1.,1.,1.,x,-x)
    sign=-1.0 if i%3==0 else 1.0
    return tuple(sign*x for x in profile)

def col(j,extreme):
    tiny=ldexp(1.,-1074)
    ntiny=sys.float_info.min
    fmax=sys.float_info.max
    if extreme:
        profiles=[
          (tiny,0.,0.),(tiny,0.,tiny),(tiny,0.,-tiny),
          (2*tiny,tiny,0.),(2*ntiny,tiny,0.),
          (fmax,ldexp(1.,970),0.),(fmax,ldexp(1.,970),ldexp(1.,918)),
          (fmax,ldexp(1.,970),-ldexp(1.,918)),(0.,0.,0.),
          (1.,ldexp(1.,-53),ldexp(1.,-110)),(1.,ldexp(1.,-53),-ldexp(1.,-110)),
          (1.,ldexp(1.,-53),0.),(nextafter(1.,inf),ldexp(1.,-53),0.)]
        center=profiles[j%len(profiles)]
    elif j % 11==0:
        base=nextafter(1.,inf) if j%2 else 1.
        center=(base,ldexp(1.,-53),ldexp((j%3)-1.,-110))
    else:
        center=(1.,0.,0.)
    z=ldexp(1.,45) if j%19==0 else 1.
    return center+(z,z)

def write_case(out,name,m,n,k,extreme):
    # Put cancelling endpoints far apart and across the 32-element K padding.
    locations=[0,k-1,k//2,1,k-2]
    rows=[row(i,extreme) for i in range(m)]
    cols=[col(j,extreme) for j in range(n)]
    flags=Counter()
    cache_rows=Counter(rows);cache_cols=Counter(cols)
    for a,nr in cache_rows.items():
        for b,nc in cache_cols.items():
            _,tags=dot_ref(a,b)
            for tag in tags: flags[tag]+=nr*nc
    with (out/(name+'.bin')).open('wb') as file:
        file.write(struct.pack('<4I',m,n,k,m*n))
        for v in rows+cols:
            entries=array('d',[0.0])*k
            for idx,x in zip(locations,v): entries[idx]=x
            if sys.byteorder!='little': entries.byteswap()
            entries.tofile(file)
        for i,a in enumerate(rows):
            entries=array('Q')
            for j,b in enumerate(cols): entries.extend((i*n+j,dot_ref(a,b)[0]))
            if sys.byteorder!='little': entries.byteswap()
            entries.tofile(file)
    return dict(case=name,m=m,n=n,k=k,checked=m*n,**flags)

def main():
    out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
    records=[write_case(out,'allcr_97x67x33',97,67,33,True),
             write_case(out,'allcr_1537x1025x1025',1537,1025,1025,False)]
    keys=list(dict.fromkeys(k for r in records for k in r))
    csvout=csv.DictWriter(sys.stdout,fieldnames=keys,restval=0)
    csvout.writeheader();csvout.writerows(records)
if __name__=='__main__':main()
