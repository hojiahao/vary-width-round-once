#!/usr/bin/env python3
"""Render the two manuscript figures from the recorded full-solve wall times."""
import argparse
import csv
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent
PAPERS = HERE.parents[1] / "papers"


def paired_savings(path):
    timings = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            pair, method = int(row["round"]), row["method"]
            if pair == 0 or method not in {"uniform", "auto-mixed"}:
                continue
            methods = timings.setdefault(pair, {})
            if method in methods:
                raise ValueError(f"Repeated method in round {pair} of {path}")
            methods[method] = float(row["total_ms"])
    rounds = sorted(timings)
    if not rounds or rounds != list(range(1, rounds[-1] + 1)):
        raise ValueError(f"Missing timed round in {path}")
    return [timings[i]["uniform"] - timings[i]["auto-mixed"] for i in rounds]


def figure(width, font, runs):
    lines = [
        r"\documentclass[tikz,border=0bp]{standalone}",
        r"\usepackage[T1]{fontenc}", font,
        r"\definecolor{ink}{HTML}{23313A}",
        r"\definecolor{points}{HTML}{17618C}",
        r"\definecolor{median}{HTML}{AD4C21}",
        r"\definecolor{grid}{HTML}{D3DADD}",
        r"\begin{document}",
        r"\begin{tikzpicture}[x=1bp,y=1bp,every node/.style={inner sep=0pt,"
        r"outer sep=0pt,text=ink,font=\fontsize{9}{10}\selectfont}]",
        rf"\useasboundingbox (0,0) rectangle ({width:.3f},128);",
    ]

    def label(x, y, value, anchor="center"):
        lines.append(rf"\node[anchor={anchor}] at ({x:.3f},{y:.3f}) {{{value}}};")

    def rule(a, b, y, style):
        lines.append(rf"\draw[{style}] ({a:.3f},{y:.3f}) -- ({b:.3f},{y:.3f});")

    label(2, 120, "Full solve time saved (ms)", "west")
    median_style = "median,line width=.9bp,dash pattern=on 3bp off 1.5bp"
    rule(width-59, width-46, 120, median_style)
    label(width-42, 120, "Median", "west")
    label((width + 18) / 2, 7, "Paired round")
    tick = 4
    low = tick * math.floor(min(0, *(min(run) for run in runs)) / tick)
    high = tick * math.ceil(max(0, *(max(run) for run in runs)) / tick)

    def axis_y(milliseconds):
        return 25 + 68 * (milliseconds - low) / (high - low)

    for value in range(low, high + 1, tick):
        label(16, axis_y(value), str(value).replace("-", r"\textminus{}"), "east")

    panels = [
        (22, 77, "Run 1", (1, 4, 7)),
        (92, width - 5, "Run 2", (1, 10, 20, 31)),
    ]
    for values, (left, right, title, xticks) in zip(runs, panels):
        label(left, 106, rf"\textbf{{{title}}} ({len(values)} pairs)", "west")
        for value in range(low, high + 1, tick):
            style = "ink!75,line width=.65bp" if value == 0 else "grid,line width=.35bp"
            rule(left - 1, right + 1, axis_y(value), style)
        rule(left - 1, right + 1, axis_y(statistics.median(values)),
             median_style)
        for idx, value in enumerate(values, 1):
            x = left + (idx - 1) * (right - left) / (len(values) - 1)
            lines.append(rf"\fill[points] ({x:.3f},{axis_y(value):.3f}) circle[radius=1.6bp];")
            if idx in xticks:
                label(x, 17, str(idx))
    return "\n".join(lines + [r"\end{tikzpicture}", r"\end{document}", ""])


def render(tex_path, pdf_path, source):
    tex_path.parent.mkdir(parents=True, exist_ok=True)
    tex_path.write_text(source, encoding="utf-8")
    with tempfile.TemporaryDirectory() as build:
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", str(tex_path.resolve())],
                       cwd=build, check=True, stdout=subprocess.DEVNULL,
                       env={**os.environ, "SOURCE_DATE_EPOCH": "1796601600",
                            "FORCE_SOURCE_DATE": "1"})
        shutil.copyfile(Path(build) / (tex_path.stem + ".pdf"), pdf_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default=HERE / "results", type=Path)
    parser.add_argument("--icml", default=PAPERS / "icml2027" / "figures", type=Path)
    parser.add_argument("--sc", default=PAPERS / "sc27" / "samples" / "figures", type=Path)
    args = parser.parse_args()
    runs = [paired_savings(args.results / name / "timings.csv")
            for name in ["bcsstk14", "replication-bcsstk14"]]
    icml = "ICML2027-Fig07-Paired-Solve-Savings"
    sc = "SC27-Fig09-Paired-Solve-Savings-Single-Column"
    render(args.icml / "analysis" / (icml + ".tex"), args.icml / (icml + ".pdf"),
           figure(234.0, r"\usepackage{times}", runs))
    render(args.sc / (sc + ".tex"), args.sc / (sc + ".pdf"),
           figure(240.2466, r"\usepackage[tt=false,type1=true]{libertine}\renewcommand{\familydefault}{\sfdefault}", runs))


if __name__ == "__main__":
    main()
