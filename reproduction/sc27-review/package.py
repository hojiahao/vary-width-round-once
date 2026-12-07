"""Make a deterministic anonymous review ZIP using an explicit source allowlist."""
import argparse
import hashlib
import io
import json
import tarfile
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PREP = Path(__file__).resolve().parent
MANUSCRIPT_TABLE = 'papers/sc27/samples/sections/evaluation.tex'


def members():
    paths=(PREP/'input-files.txt').read_text().splitlines()
    if len(paths) != len(set(paths)):
        raise ValueError('duplicate review input')
    files={name: (ROOT/name).read_bytes() for name in paths}
    source = (ROOT/MANUSCRIPT_TABLE).read_text()
    marker = source.index(r'\label{tab:a100-mixed}')
    start = source.rindex(r'\begin{table}',0,marker)
    end = source.index(r'\end{table}',marker)+len(r'\end{table}')
    files[MANUSCRIPT_TABLE] = (source[start:end]+'\n').encode()
    # Keep hardware/software details while dropping the author's public commit identifier.
    env_path='runbooks/eigenspectrum/results/artifact-reproduction-a100/env.json'
    env=json.loads(files[env_path])
    del env['implementation']
    files[env_path]=(json.dumps(env,indent=2)+'\n').encode()
    for name in ('README.md','check-review.sh','run-gpu.sh'):
        files[name] = (PREP/name).read_bytes()
    files['SC27-review-form.md']=(ROOT/'papers/sc27/samples/artifact/SC27-review-form.md').read_bytes()
    files['THIRD-PARTY.md']=(PREP.parent/'sc27-third-party.md').read_bytes()
    return files


def build(out):
    files=members()
    banned=re.compile(r'/home/[^\s]+|/root/|@outlook\.com|github\.com/hojiahao|hojiahao|jiahao he|jiahao\.he|贺家豪|智软通|shenzhen zh|funhpc\.com|runpod\.io|root@|ssh-(?:rsa|ed25519) |-----BEGIN [^\n]*PRIVATE KEY',re.I)
    for name,contents in files.items():
        if name=='runbooks/eigenspectrum/nearsum/ozblas-1.5a02.tgz':
            if hashlib.sha256(contents).hexdigest()!='f3a787c6facc09a2e0e7d0ee7442bdf42eead2b038be12c8da445bb6e8963f1c':
                raise ValueError('unexpected MIT upstream source archive')
            with tarfile.open(fileobj=io.BytesIO(contents),mode='r:gz') as tar:
                for entry in tar:
                    path=Path(entry.name)
                    if path.is_absolute() or '..' in path.parts or not (entry.isdir() or entry.isfile()):
                        raise ValueError('unexpected upstream path: '+entry.name)
                    if entry.isfile():
                        data=tar.extractfile(entry).read()
                        if b'\0' in data or banned.search(data.decode('latin1').replace('/home/mukunoki/', '')):
                            raise ValueError('unexpected upstream content: '+entry.name)
            continue
        if banned.search(name) or banned.search(contents.decode('utf-8')):
            raise ValueError(f'Identifying or private content in {name}')
    manifest=''.join(f'{hashlib.sha256(data).hexdigest()}  {name}\n' for name,data in sorted(files.items()))
    files['SHA256SUMS']=manifest.encode()
    out.parent.mkdir(parents=True,exist_ok=True)
    tmp=out.with_suffix('.pending')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for name,data in sorted(files.items()):
            info=zipfile.ZipInfo('sc27-review-artifact/'+name,(2026,1,1,0,0,0))
            info.external_attr=0o100644<<16
            info.compress_type=zipfile.ZIP_DEFLATED
            archive.writestr(info,data)
    tmp.replace(out)
    print(f'{len(files)} anonymous files, {out.stat().st_size} bytes, {hashlib.sha256(out.read_bytes()).hexdigest()}')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    build(parser.parse_args().output)
