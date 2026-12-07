"""Recreate the six hashed corpus files from public Ubuntu package contents."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path


def prepare(root, output):
    manifest = json.loads(Path(__file__).with_name("corpus.json").read_text())
    contents = {}
    for record in manifest:
        source = root / record["source"]
        data = source.read_bytes()
        if source.suffix == ".gz":
            data = gzip.decompress(data)
        if len(data) != record["bytes"] or hashlib.sha256(data).hexdigest() != record["sha256"]:
            raise ValueError(f"corpus source differs from the published revision: {source}")
        contents[record["file"]] = data
    output.mkdir(parents=True, exist_ok=True)
    for filename, data in contents.items():
        (output / filename).write_bytes(data)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sysroot", type=Path, default=Path("/"),
                        help="installed system or directory of extracted Ubuntu package contents")
    args = parser.parse_args()
    prepare(args.sysroot, args.output)
