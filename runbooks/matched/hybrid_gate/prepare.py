"""Stage the frozen v1 trial with one additional gate arm (id 7)."""
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
src = Path(sys.argv[1])
out = Path(sys.argv[2])
out.mkdir(exist_ok=False)
for name in ("gpu_methods.cuh", "gpu_residue.cuh", "gpu_wide.cuh", "gpu_direct_crt.cuh",
             "short_dot_selector.hpp", "layout_plan.cuh", "paired.cu", "paired.py",
             "selector_trial.py", "run_matched.py", "eft_gram.cu", "eft_gram.py",
             "eft_tiled.cu", "eft_tiled.py", "hybrid.py", "hybrid_inputs.py", "manifest.csv"):
    shutil.copyfile(src/name, out/name)
shutil.copyfile(HERE/"block_gate.cuh", out/"block_gate.cuh")
source = (src/"hybrid.cu").read_text()
for old, new in (
    ("shape_arm, hybrid_arm };", "shape_arm, hybrid_arm, block_arm };"),
    ("bool gram_match(Product* d) {", '#include "block_gate.cuh"\nbool gram_match(Product* d, bool block) {'),
    ("    gram_identity<<<blocks,256>>>", """    if (block)
        block_identity<<<blocks,256>>>(d->a.value, d->bt.value, length, d->errors.value+1);
    else
        gram_identity<<<blocks,256>>>"""),
    ("arm == shape_arm || arm == hybrid_arm", "arm == shape_arm || arm == hybrid_arm || arm == block_arm"),
    ("arm == hybrid_arm && d->m == d->n", "(arm == hybrid_arm || arm == block_arm) && d->m == d->n"),
    ("gram_match(d)", "gram_match(d, arm == block_arm)"),
    ("case shape_arm: case hybrid_arm: break;", "case shape_arm: case hybrid_arm: case block_arm: break;"),
):
    if source.count(old) != 1:
        raise RuntimeError(f"ambiguous or missing anchor {old}")
    source = source.replace(old, new)
(out/"hybrid.cu").write_text(source)
(out/"build.sh").write_text((src/"build.sh").read_text().replace("-o hybrid.so", "-o gate.so"))
