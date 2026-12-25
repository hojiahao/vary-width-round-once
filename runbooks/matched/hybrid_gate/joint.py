"""From sc/, stage a separate DSO with both v1 and v2 and the same external arms."""
from pathlib import Path
import shutil

source = Path("hybrid_peers")
dest = Path("gate_peers")
dest.mkdir(exist_ok=False)
shutil.copyfile(source/"all.cu", dest/"all.cu")
for name, edits in (
    ("build.sh", (("combo/", "gate2/"), ("-Icombo ", "-Igate2 "))),
    ("run.py", (('Path.cwd()/"combo"', 'Path.cwd()/"gate2"'),
                ('from hybrid import SEED', 'import hybrid\nhybrid.METHODS += ("block",)\nfrom hybrid import SEED'),
                ('"layout", "hybrid")', '"layout", "hybrid", "block")'),
                ('if method == "hybrid":', 'if method in ("hybrid", "block"):'),
                ('    for method, rows in samples.items():',
                 '''    for before, after in zip(samples["hybrid"], samples["block"]):
        if any(before[k] != after[k] for k in ("selected", "identity_check", "replayed")):
            raise ArithmeticError("V1/V2 selection mismatch")
    for method, rows in samples.items():'''))),
):
    text = (source/name).read_text()
    for old, new in edits:
        if old not in text:
            raise ValueError(f"missing {old}")
        text = text.replace(old, new)
    (dest/name).write_text(text)
