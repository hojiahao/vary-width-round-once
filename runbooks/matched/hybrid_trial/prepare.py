"""Place just the hybrid trial and its frozen dependencies in a fresh directory."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


HERE = Path(__file__).resolve().parent
MATCHED = HERE.parent
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=False)
with tempfile.TemporaryDirectory() as temporary:
    layout = Path(temporary) / "layout"
    subprocess.run([sys.executable, "-IB", str(MATCHED / "layout_trial/prepare.py"), str(layout)],
                   check=True)
    for name in ("gpu_methods.cuh", "gpu_residue.cuh", "gpu_wide.cuh", "gpu_direct_crt.cuh",
                 "short_dot_selector.hpp", "layout_plan.cuh", "paired.cu", "paired.py",
                 "selector_trial.py", "run_matched.py"):
        shutil.copyfile(layout / name, out / name)
for name in ("eft_tiled.cu", "eft_tiled.py", "eft_gram.cu", "eft_gram.py"):
    shutil.copyfile(MATCHED / name, out / name)
for source in HERE.iterdir():
    if source.is_file() and source.name != "prepare.py":
        shutil.copyfile(source, out / source.name)
