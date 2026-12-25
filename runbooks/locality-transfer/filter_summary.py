"""Check paired diffusion trials and regenerate Table 11B and Figure 10."""
import argparse
import csv
import json
from math import log2
from pathlib import Path
from statistics import median
import shutil
import subprocess
import tempfile

from summarize import paired, read_csv

SCALES = (100, 150, 200, 250)
TARGET = "filtered_calibrated"
METHODS = ("uniform", "bins32", "calibrated", "filtered_uniform", "filtered_bins32",
           TARGET, "nearsum", "g20fast", "g20accurate")


def read_trials(root):
    data = root / "filter-study"
    meta = json.loads((data / "meta.json").read_text())
    previous = root / "measurements"
    inputs = json.loads((previous / "inputs.json").read_text())
    cases = {f"fiji_{scale}": set(METHODS) for scale in SCALES}
    for name in cases.keys() & inputs.keys():
        for field in ("left", "transposed_right", "reference"):
            if inputs[name][field] != meta[name][field]:
                raise ValueError(f"{name} changed {field}")
    for row in read_csv(previous / "applications.csv"):
        if row["case"] in cases:
            info = meta[row["case"]]
            if (row["readout"], row["statistic"]) != (info["readout"], info["mean_square"]):
                raise ValueError("Earlier scientific result differs")
    rows = read_csv(data / "paired.csv")
    if {row["scope"] for row in rows} != {"product", "application"}:
        raise ValueError("Unexpected timing scope")
    timings = {}
    signatures = {}
    for scope, rounds, warmups in (("product", 21, 2), ("application", 7, 1)):
        trials = [row for row in rows if row["scope"] == scope]
        for name, rnd, block in paired(trials, cases, rounds, warmups):
            for method, row in block.items():
                bad = int(row["mismatches"])
                equals = row["sha256"] == meta[name]["reference"]
                signature = row["sha256"], bad, row["bin"]
                if not 0 <= bad <= 1_000_000 or equals != (bad == 0):
                    raise ValueError(f"Inconsistent audit for {name}/{method}")
                if signatures.setdefault((name, method), signature) != signature:
                    raise ValueError(f"Nonrepeatable product or plan for {name}/{method}")
                if scope == "application" and row["readout"] != meta[name]["readout"]:
                    raise ValueError(f"Inconsistent displacement for {name}/{method}")
                if rnd > 0:
                    timings.setdefault((scope, name, method), []).append(int(row["ns"]))
        if scope == "product":
            # Only methods matching the exact reference enter the application trial.
            for name, eligible in cases.items():
                eligible.difference_update(m for m in METHODS if signatures[name, m][1])
                if not set(METHODS[:-2]) <= eligible:
                    raise ValueError(f"Missing exact comparator for {name}")
                for plan in ("uniform", "bins32", "calibrated"):
                    if signatures[name, plan][2] != signatures[name, "filtered_" + plan][2]:
                        raise ValueError(f"Filter changed partition for {name}/{plan}")
    return timings, signatures


def summarize(timings, signatures, path):
    ratios = {}
    with path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["scope", "case", "method", "bin", "rounds", "mismatches",
                         "median_ms", "median_method_over_filtered_calibrated", "filtered_calibrated_wins"])
        for (scope, case, method), ns in sorted(timings.items()):
            _, bad, plan = signatures[case, method]
            comparison = ["", ""]
            if not bad:
                baseline = timings[scope, case, TARGET]
                paired_ratios = [t / b for t, b in zip(ns, baseline)]
                ratios[scope, case, method] = paired_ratios
                comparison = [f"{median(paired_ratios):.6f}", sum(r > 1 for r in paired_ratios)]
            writer.writerow([scope, case, method, plan, len(ns), bad, f"{median(ns)/1e6:.6f}", *comparison])
    return ratios


def table(timings, signatures, path):
    labels = {
        "uniform": "Uniform", "bins32": r"32-bit bins\ourplan{}",
        "calibrated": r"Calibrated\ourplan{}", "nearsum": "NearSum",
        "filtered_uniform": r"Filtered uniform\ourplan{}",
        "filtered_bins32": r"Filtered 32-bit\ourplan{}",
        TARGET: r"Filtered calibrated\ourplan{}",
    }
    rows = [
        r"% Regenerate with runbooks/locality-transfer/filter_summary.py.",
        r"\begin{tabularx}{\columnwidth}{>{\raggedright\arraybackslash}Xrrrr}",
        r"\toprule",
        r"\rowcolor{ResultHeader}",
        r"\textbf{B}~~Diffusion & 100 km & 150 km & 200 km & 250 km \\",
        r"\midrule",
    ]
    cases = [f"fiji_{scale}" for scale in SCALES]
    if any(signatures[case, method][1] for case in cases for method in labels):
        raise ValueError("A method in the matched comparison missed correct rounding")
    best = {case: min(median(timings["product", case, key]) for key in labels)
            for case in cases}
    for method, label in labels.items():
        if method == "filtered_uniform":
            rows.append(r"\midrule")
        if method.startswith("filtered_"):
            rows.append(r"\rowcolor{ResultMint}")
        elif method in ("bins32", "calibrated"):
            rows.append(r"\rowcolor{ResultBlue}")
        cells = [label]
        for case in cases:
            value = median(timings["product", case, method])
            ms = f"{value / 1e6:.2f}"
            cells.append(r"\textbf{" + ms + "}" if value == best[case] else ms)
        rows.append(" & ".join(cells) + r" \\")
    rows.append(r"\bottomrule\end{tabularx}")
    path.write_text("\n".join(rows) + "\n")


def figure(ratios, pdf):
    source = [
        r"\documentclass[tikz,border=0bp]{standalone}",
        r"\usepackage[T1]{fontenc}\usepackage[tt=false,type1=true]{libertine}",
        r"\renewcommand{\familydefault}{\sfdefault}",
        r"\definecolor{prod}{HTML}{215DB6}\definecolor{app}{HTML}{B75916}",
        r"\definecolor{ink}{HTML}{172D48}\definecolor{grid}{HTML}{D2DFEE}",
        r"\begin{document}\begin{tikzpicture}[x=1bp,y=1bp,text=ink,font=\fontsize{8.5}{10}\selectfont]",
        r"\useasboundingbox (0,0) rectangle (240,109);",
        r"\fill[prod!7] (0,96) rectangle (240,109);",
        r"\fill[prod] (50,102.5) circle[radius=2bp];",
        r"\node[anchor=west] at (53,102.5) {Product};",
        r"\fill[app] (124,105)--(126.6,100.1)--(121.4,100.1)--cycle;",
        r"\node[anchor=west] at (127,102.5) {Full calculation};",
        r"\node at (15,88) {km};",
        r"\node at (80,88) {\textbf{vs.\ NearSum}};",
        r"\node at (185,88) {\textbf{vs.\ filtered uniform}};",
        r"\fill[prod!5] (33,23) rectangle (125,80);",
        r"\fill[app!6] (137,23) rectangle (178,80);",
        r"\fill[prod!5] (178,23) rectangle (235,80);",
        r"\foreach \y in {37,51,65}{\draw[grid,line width=.4bp] (5,\y)--(235,\y);}",
        r"\node at (131,5) {Speedup of the filtered calibrated plan};",
    ]
    for index, scale in enumerate(SCALES):
        source.append(rf"\node at (15,{72-index*14}) {{{scale}}};")
    panels = [("nearsum", (1, 2, 4, 8, 16), lambda x: 33 + 20*log2(x)),
              ("filtered_uniform", (0.8, 1, 1.2), lambda x: 138 + 160*(x-0.75))]
    for base, ticks, project in panels:
        for tick in ticks:
            x = project(tick)
            style = "ink,densely dashed" if tick == 1 else "grid"
            source.append(rf"\draw[{style},line width=.45bp] ({x:.2f},23)--({x:.2f},80);")
            source.append(rf"\node at ({x:.2f},17) {{{tick}}};")
        for index, scale in enumerate(SCALES):
            for scope, color, shift in (("product", "prod", 3), ("application", "app", -3)):
                values = ratios[scope, f"fiji_{scale}", base]
                left, center, right = map(project, (min(values), median(values), max(values)))
                y = 72 - index*14 + shift
                source.append(rf"\draw[{color},line width=.85bp] ({left:.2f},{y})--({right:.2f},{y});")
                for endpoint in (left, right):
                    source.append(rf"\draw[{color},line width=.6bp] ({endpoint:.2f},{y-1.25})--({endpoint:.2f},{y+1.25});")
                if scope == "application":
                    # Put the median on the side opposite the raw timing range.
                    if base == "nearsum":
                        label_x, align = (37, "west") if center >= 74 else (125, "east")
                    else:
                        label_x, align = (138, "west") if center >= project(1) else (233, "east")
                    source.append(rf"\node[anchor={align},text=app,inner sep=0pt,font=\bfseries\fontsize{{7.6}}{{8}}\selectfont] at ({label_x},{y}) {{{median(values):.2f}\texttimes}};")
                if scope == "product":
                    source.append(rf"\fill[prod] ({center:.2f},{y}) circle[radius=2bp];")
                else:
                    source.append(rf"\fill[app] ({center:.2f},{y+2.4})--++(2.5,-4.5)--++(-5,0)--cycle;")
    source.append(r"\end{tikzpicture}\end{document}")
    with tempfile.TemporaryDirectory() as tmp:
        tex = Path(tmp) / "figure.tex"
        tex.write_text("\n".join(source) + "\n")
        subprocess.run(["pdflatex", "-halt-on-error", "-interaction=batchmode", tex.name],
                       cwd=tmp, check=True)
        shutil.copyfile(tex.with_suffix(".pdf"), pdf)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--figure", type=Path)
    parser.add_argument("--tex", type=Path)
    args = parser.parse_args()
    timings, signatures = read_trials(args.results)
    ratios = summarize(timings, signatures, args.summary)
    if args.tex:
        table(timings, signatures, args.tex)
    if args.figure:
        figure(ratios, args.figure)
