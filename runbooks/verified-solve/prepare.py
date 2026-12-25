"""Prepare the smaller matrix and regenerate its original dense interval capture."""
import argparse
import hashlib
import os
import subprocess
import tarfile
from pathlib import Path
from urllib.request import urlopen

SOURCE = "https://www.cise.ufl.edu/research/sparse/MM/HB/bcsstk10.tar.gz"
SOURCE_HASH = "674e63c9298f4ad8b66290c227687dc4d092c5741219be055e23b4ca1087e078"
EXPECTED = {
    "bcsstk10.txt": "3149b899e357b610375677e27f08416a4e74bf62c9ed602790ece2a4edf8cdd0",
    "bcsstk10.operands": "45c3647ffff78da272e458c3471a3d6b2274d0d845c1b46ee49665e01b96b2ae",
    "bcsstk10.endpoints": "26582f82a12dfd5ac84b49beeb8c28b750688db145b5ec2efda0979e99b5aadc",
}


def verify(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"unexpected SHA-256 for {path.name}")


def prepare(binary, directory, source=None):
    directory.mkdir(parents=True, exist_ok=True)
    source = source or directory / "bcsstk10.tar.gz"
    if not source.exists():
        with urlopen(SOURCE, timeout=60) as response:
            source.write_bytes(response.read())
    verify(source, SOURCE_HASH)
    with tarfile.open(source) as archive:
        matrix = archive.extractfile("bcsstk10/bcsstk10.mtx")
        rows = (s for s in matrix if not s.startswith(b"%"))
        n, m, count = map(int, next(rows).split())
        if (n, m, count) != (1086, 1086, 11578):
            raise ValueError("unexpected BCSSTK10 dimensions")
        dense = [[0.0] * n for _ in range(n)]
        for line in rows:
            row, col, value = line.split()
            i, j = int(row) - 1, int(col) - 1
            dense[i][j] = dense[j][i] = float(value)
    path = directory / "bcsstk10.txt"
    with path.open("w") as out:
        print(n, n, file=out)
        for row in dense:
            print(" ".join(format(x, ".17g") for x in row), file=out)
    verify(path, EXPECTED[path.name])
    if binary is None:
        return
    subprocess.run([binary.resolve(), "--capture", path, directory / "bcsstk10"],
                   env=dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"), check=True)
    for name, digest in EXPECTED.items():
        verify(directory / name, digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    prepare(args.binary, args.directory)
