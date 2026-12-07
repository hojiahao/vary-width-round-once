"""Fetch matching published weights/config/tokenizer and verify the upstream SHA-256."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

MODELS = json.loads(Path(__file__).with_name("checkpoints.json").read_text())


def fetch(model, cache):
    pinned = MODELS[model]
    repo = pinned["repo"]
    dest = cache / model
    dest.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name, info in pinned["files"].items():
        target = dest / name
        if not target.exists():
            source = f"https://modelscope.cn/models/{repo}/resolve/{info['Revision']}/{name}"
            part = target.with_suffix(target.suffix + ".part")
            with urllib.request.urlopen(source, timeout=90) as response, part.open("wb") as out:
                for chunk in iter(lambda: response.read(1 << 20), b""):
                    out.write(chunk)
            with part.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != info["Sha256"]:
                    raise ValueError(f"checksum mismatch for {name}")
            part.replace(target)
        else:
            with target.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != info["Sha256"]:
                    raise ValueError(f"checksum mismatch for cached {name}")
        manifest[name] = {k: info[k] for k in ("Sha256","Revision","Size")}
        print(model, name, target.stat().st_size, flush=True)
    (dest / "checkpoint.json").write_text(json.dumps({"repo":repo, "files":manifest},indent=2)+"\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    fetch(args.model, args.cache)
