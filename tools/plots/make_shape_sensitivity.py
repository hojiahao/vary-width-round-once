"""Rebuild the SC shape-sensitivity figure using the archived paired A100 rounds."""

import csv
import math
import os
import shutil
import statistics
import subprocess
import tempfile
from collections import Counter, defaultdict
from pathlib import Path


HERE = Path(__file__).resolve().parent
STEM = "SC27-Fig03-Shape-Sensitivity-Single-Column"


def read_input_medians():
    times = defaultdict(lambda: defaultdict(dict))
    shapes = {}
    for batch in ("v1", "v2", "shape"):
        with (HERE.parents[1] / "experiments/results/timings" / "buckets" / f"auto-{batch}.csv").open(newline="") as file:
            for row in csv.DictReader(file):
                case, method = row["case"], row["method"]
                if method not in ("auto", "group32"):
                    continue
                shape = tuple(int(row[key]) for key in ("m", "n", "k"))
                if shapes.setdefault(case, shape) != shape:
                    raise ValueError(f"Conflicting shapes for {case}")
                rounds = times[case][method]
                rep, elapsed = int(row["rep"]), float(row["ms"])
                if rep in rounds or not math.isfinite(elapsed) or elapsed <= 0:
                    raise ValueError(f"Invalid timing for {case}, {method}, round {rep}")
                if int(row["mismatches"]) or int(row["checked"]) != 512:
                    raise ValueError(f"Invalid output check for {case}, {method}, round {rep}")
                rounds[rep] = elapsed

    medians = []
    for case, methods in times.items():
        if set(methods) != {"group32", "auto"} or any(
            rounds.keys() != set(range(11)) for rounds in methods.values()
        ):
            raise ValueError(f"Incomplete paired timings for {case}")
        medians.append((shapes[case], statistics.median(methods["group32"].values()),
                        statistics.median(methods["auto"].values())))
    if sorted(Counter(shapes.values()).values()) != [3] * 3 + [6] * 7:
        raise ValueError("Expected 51 distinct inputs across the original ten shapes")
    return medians


def saving(records):
    fixed = math.fsum(row[1] for row in records)
    selected = math.fsum(row[2] for row in records)
    return 100 * (fixed - selected) / fixed


def render(records):
    # x and y are in PDF points. The acmart sigconf column is 241.14749 TeX pt.
    parts = [r"""\documentclass[tikz,border=0bp]{standalone}
\usepackage[T1]{fontenc}
\usepackage[tt=false,type1=true]{libertine}
\definecolor{ink}{HTML}{172D48}
\definecolor{blue}{HTML}{215DB6}
\definecolor{rust}{HTML}{B75916}
\definecolor{grid}{HTML}{D2DFEE}
\definecolor{muted}{HTML}{49607A}
\begin{document}
\begin{tikzpicture}[x=1bp,y=1bp,every node/.style={inner sep=0pt,text=ink,font=\sffamily\fontsize{8.5}{9}\selectfont}]
\useasboundingbox (0,0) rectangle (240.247,162);
\fill[blue!9] (0,149) rectangle (240,162);
\fill[rust!6] (106,14) rectangle (136,148);
\fill[blue!5] (136,14) rectangle (211,148);
\fill[blue!10] (0,136) rectangle (240,148);
\node[anchor=west] at (1,155) {\textbf{Omitted shape}};
\node at (92,155) {\textbf{Inputs}};
\node at (172,155) {\textbf{Selector time saved (\%)}};
"""]
    def x(percent):
        return 136 + 60 * percent

    for percent in (-0.5, 0, 0.5, 1):
        pos = x(percent)
        style = "muted,line width=.65bp" if percent == 0 else "grid,line width=.45bp"
        parts.append(rf"\draw[{style}] ({pos},15) -- ({pos},148);")
        tick = r"\textminus 0.5" if percent < 0 else f"{percent:g}"
        parts.append(rf"\node at ({pos},7) {{{tick}}};")

    def row(label, count, percent, y, full=False):
        pos = x(percent)
        color = "rust" if percent < 0 else "blue"
        sign = r"\textminus{}" if percent < 0 else "+"
        parts.extend([
            rf"\node[anchor=west] at (1,{y}) {{{label}}};",
            rf"\node at (92,{y}) {{{count}}};",
            rf"\node[anchor=east,text={color}] at (239,{y}) {{{sign}{abs(percent):.2f}}};",
            rf"\draw[{color}!70,line width=1bp] ({x(0)},{y}) -- ({pos},{y});",
        ])
        if full:
            parts.append(rf"\fill[ink] ({pos},{y+3.2}) -- ({pos+3.2},{y}) -- "
                         rf"({pos},{y-3.2}) -- ({pos-3.2},{y}) -- cycle;")
        else:
            parts.append(rf"\filldraw[fill={color},draw=white,line width=.35bp] "
                         rf"({pos},{y}) circle[radius=2.2bp];")

    row(r"\textbf{None (all inputs)}", len(records), saving(records), 142, full=True)
    parts.append(r"\draw[grid,line width=.5bp] (1,135.5) -- (239,135.5);")
    subsets = []
    for shape in {record[0] for record in records}:
        kept = [record for record in records if record[0] != shape]
        subsets.append((saving(kept), shape, len(kept)))
    for index, (percent, shape, count) in enumerate(sorted(subsets, reverse=True)):
        label = r"\,\texttimes\,".join(map(str, shape))
        row(label, count, percent, 128 - 12 * index)
    parts.extend([r"\end{tikzpicture}", r"\end{document}"])

    with tempfile.TemporaryDirectory() as work:
        tex = Path(work) / f"{STEM}.tex"
        tex.write_text("\n".join(parts) + "\n", encoding="utf-8")
        env = os.environ.copy()
        env.setdefault("SOURCE_DATE_EPOCH", "0")
        built = subprocess.run(["pdflatex", "-halt-on-error", "-interaction=nonstopmode", tex.name],
                               cwd=work, env=env, stdout=subprocess.PIPE, text=True)
        if built.returncode:
            raise RuntimeError(built.stdout[-3000:])
        shutil.copyfile(tex.with_suffix(".pdf"), HERE / f"{STEM}.pdf")


if __name__ == "__main__":
    render(read_input_medians())
