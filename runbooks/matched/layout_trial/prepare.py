"""Stage a separate ten-policy A100 build from the nine-policy sources.

Run python3 -IB runbooks/matched/layout_trial/prepare.py /tmp/layout and
then bash run.sh results from the new /tmp/layout directory.
"""
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
MATCHED = HERE.parent
CUDA = MATCHED.parents[1] / "src/cuda"
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=False)


def stage(source, edits, name=None):
    text = source.read_text()
    for old, new in edits:
        if text.count(old) != 1:
            raise ValueError(f"{source}: ambiguous or missing anchor {old!r}")
        text = text.replace(old, new)
    (OUT / (name or source.name)).write_text(text)


for name in ("gpu_wide.cuh", "gpu_residue.cuh", "gpu_direct_crt.cuh", "short_dot_selector.hpp"):
    shutil.copyfile(CUDA / name, OUT / name)
for name in ("paired.cu", "paired.py", "run_matched.py", "selector_trial_audit.py"):
    shutil.copyfile(MATCHED / name, OUT / name)
for name in ("layout_plan.cuh", "layout_reference.py", "run.sh", "PROTOCOL.md", "manifest.csv"):
    shutil.copyfile(HERE / name, OUT / name)
stage(CUDA / "gpu_methods.cuh", [
    ("width_rule, automatic_short_dot,", "width_rule, automatic_short_dot, automatic_layout,"),
    ("inline Method histogram_plan(", '#include "layout_plan.cuh"\n\ninline Method histogram_plan('),
    ("const bool hist = method == Method::automatic_hist ||",
     "const bool layout = method == Method::automatic_layout;\n"
     "        const bool hist = layout || method == Method::automatic_hist ||"),
    ("if (hist && large_product) {",
     "if (layout && k_ <= 256) {\n"
     "            selected_ = detail::layout_plan(left_.host_width, right_.host_width, k_, rows, cols);\n"
     "        } else if (hist && large_product) {"),
])
if sys.argv[2:] == ["--gpu-only"]:
    # The paired trial fits its own stage model and only needs the layout arm.
    raise SystemExit(0)
archive = MATCHED.parents[2] / "data/experiments/results/sc27-a100-selector-20261223"
shutil.copyfile(archive / "calibration.csv", OUT / "calibration.csv")
stage(MATCHED / "selector_trial.cu", [
    ("case 8: return Method::automatic_short_dot;",
     "case 8: return Method::automatic_short_dot;\n        case 9: return Method::automatic_layout;"),
])
stage(MATCHED / "selector_trial.py", [
    ("eight policies and an optional short-dot candidate", "ten policies including the layout candidate"),
    ('METHODS + ("short_dot",)', 'METHODS + ("short_dot", "layout")'),
    ('    if choices["width"] !=', '''    if "layout" in choices:
        if k > 256 and choices["layout"] != choices["auto_hist32"]:
            raise ValueError("long plan changed")
        if k <= 256 and choices["layout"] not in ("global", "group32"):
            raise ValueError("unexpected layout decision")
    if choices["width"] !='''),
    ("include the candidate as a ninth policy", "include both candidates"),
])
stage(MATCHED / "selector_boundary.py", [
    ("Prospective 48-input A100 boundary trial", "Prospective 48-input A100 layout trial"),
    ("BASE = ((1024, 112, 96), (1792, 192, 224), (768, 160, 384))",
     "BASE = ((992, 144, 112), (2112, 208, 240), (864, 192, 448))"),
    ("SEED = 27851000", "SEED = 27862000"),
    ('MODES = ("dense", "mixture")', '''from layout_reference import reference_plan
MODES = ("p125", "p500", "p875", "dense")
EIGHTHS = dict(zip(MODES, (1, 4, 7, 8)))'''),
    ("            for q in range(22, 26):", "            for q in (22, 25):"),
    ("    for q in range(22, 26):", "    for q in (22, 25):"),
    ("lattice_{mode}", "layout_{mode}"),
    ('"boundary-short" if k <= 256 else "boundary-long"', '"layout-short" if k <= 256 else "layout-long"'),
    ('mode == "dense" or rng.getrandbits(3) == 0', 'rng.getrandbits(3) < EIGHTHS[mode]'),
    ("    maximum = 0", "    observed = []"),
    ("maximum = max(maximum, occupied.bit_length() - (occupied & -occupied).bit_length() + 1)",
     "observed.append(occupied.bit_length() - (occupied & -occupied).bit_length() + 1 if occupied else 0)"),
    ("return rows, maximum", "return rows, observed"),
    ("if channels(wa, wb, k) != q:",
     'spec["expected_layout"] = reference_plan(wa, wb, k) if k <= 256 else "auto_hist32"\n'
     "        if channels(max(wa), max(wb), k) != q:"),
    ("expected nine policies", "expected ten policies"),
    ('if any(r["short_dot_selected"] != r["auto_hist32_selected"] for r in long):',
     '''if any(r["layout_selected"] != r["expected_layout"] for r in short):
        raise ValueError("layout plan differs from CPU reference")
    if any(r["layout_selected"] != r["auto_hist32_selected"] for r in long):'''),
    ('    totals = {p: sum(r[p+"_ms"] for r in short) for p in ("short_dot", "auto_hist32", "group32")}',
     '''    for mode in MODES:
        audit.report(mode, [r for r in short if r["distribution"] == mode])
    totals = {p: sum(r[p+"_ms"] for r in short) for p in ("layout", "auto_hist", "auto_hist32", "group32")}'''),
    ('totals["short_dot"] < min(totals["auto_hist32"], totals["group32"])',
     'totals["layout"] < min(totals["auto_hist"], totals["auto_hist32"], totals["group32"])'),
], "layout_inputs.py")
