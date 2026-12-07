import argparse
import hashlib
import tarfile
from pathlib import Path
from urllib.request import urlopen

ap=argparse.ArgumentParser()
ap.add_argument("matrix",choices=("bcsstk06","bcsstk10"))
ap.add_argument("directory",type=Path)
opt=ap.parse_args()
name=opt.matrix
opt.directory.mkdir(exist_ok=True,parents=True)
archive=opt.directory/(name+".tar.gz")
if not archive.exists():
    with urlopen(f"https://www.cise.ufl.edu/research/sparse/MM/HB/{name}.tar.gz",timeout=20) as f:
        archive.write_bytes(f.read())
with tarfile.open(archive) as tf:
    stream=tf.extractfile(f'{name}/{name}.mtx')
    if stream.readline().decode().lower().strip()!='%%matrixmarket matrix coordinate real symmetric':
        raise ValueError('expected real symmetric Matrix Market')
    lines=(l for l in stream if not l.startswith(b'%'))
    m,n,nz=map(int,next(lines).split())
    a=[[0.]*n for _ in range(m)]
    count=0
    for line in lines:
        i,j,s=line.split()
        i=int(i)-1;j=int(j)-1
        if not 0<=j<=i<m: raise ValueError('unexpected upper triangle or index')
        a[i][j]=a[j][i]=float(s)
        count+=1
    if count!=nz or n!=m: raise ValueError('matrix header mismatch')
out=opt.directory/(name+'.txt')
with out.open('w') as f:
    print(m,n,file=f)
    for row in a:
        print(' '.join(format(x,'.17g') for x in row),file=f)
print(name,m,n,nz,hashlib.sha256(archive.read_bytes()).hexdigest(),hashlib.sha256(out.read_bytes()).hexdigest())
