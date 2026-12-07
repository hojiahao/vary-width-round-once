"""Evaluate every real capture in one tree. Publishes mirrored CSV shards atomically."""
import argparse
from pathlib import Path

from run import run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("captures", type=Path)
    p.add_argument("outputs", type=Path)
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--replace", action="store_true")
    args = p.parse_args()
    sources = sorted(args.captures.rglob("*.npz"))
    for source in sources:
        target = (args.outputs / source.relative_to(args.captures)).with_suffix(".csv")
        if not args.replace and target.is_file():
            continue
        run(source, target, args.binary, {})
        print(target, flush=True)


if __name__ == "__main__":
    main()
