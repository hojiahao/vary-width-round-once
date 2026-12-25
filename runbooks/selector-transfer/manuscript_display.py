"""Rebuild the SC table and paired-round figure from the archived application logs."""

import argparse
from pathlib import Path
from statistics import median

from paired_analysis import extract, INPUTS, EXTENSIONS, ROUNDS


HERE = Path(__file__).resolve().parent
OUTPUT = HERE.parents[1] / "build/selector-transfer"
ORDER = [
    ("PPE354", "PPE354"), ("PPE3594", "PPE3594"),
    ("BCSSTK14", "BCSSTK14"), ("BCSSTK13", "BCSSTK13"),
    ("Water-DFMP2", "Water"), ("Methane-DFMP2", "Methane"),
    ("well1033", "WELL1033"), ("illc1033", "ILLC1033"),
    ("mcp100", "mcp100"), ("mcp250-1", "mcp250-1"),
]


def measurements(raw):
    rows = {}
    for case, _ in ORDER:
        if case in EXTENSIONS:
            folder, family = EXTENSIONS[case]
        else:
            family = folder = INPUTS[case]
        if family in ("eigen", "svd"):
            filename = f"{case}-timings.csv"
        elif family == "sdp":
            filename = f"{case}/timings.csv"
        else:
            filename = "timings.csv"
        found, trial = extract(raw / folder / filename, family)
        if case != found:
            raise ValueError(f"Expected {case}, found {found}.")
        rows[case] = trial
    return rows


def summed_products(run):
    return sum(time for time, _ in run.calls.values())


def comparisons(trial, metric):
    base = [metric(trial[r, "old"]) for r in ROUNDS]
    calibrated = [metric(trial[r, "new"]) for r in ROUNDS]
    return base, [old - new for old, new in zip(base, calibrated)]


def table(rows, destination):
    def savings(differences):
        value = median(differences)
        command = "lost" if value < 0 else "saved"
        return rf"\{command}{{{value:+.3f}}}"

    family_colors = ("Blue", "Violet", "Mint", "Sand", "Gray")
    lines = [
        r"% Generated from the five-policy raw logs by manuscript_display.py.",
        r"\begin{table}[t]\centering",
        r"\caption{Five applications on A100. Reference gives median complete time with the mixed rule. Savings are median paired differences (mixed minus our calibrated rule\ourplan{}, ms). Wins count faster calibrated runs out of seven for products (P) and applications (A).}",
        r"\label{tab:calibrated-scientific}",
        r"\Description{The ten rows include eight initial inputs and two separately registered extensions, BCSSTK13 and methane. Positive savings favor the calibrated rule.}",
        r"\small\setlength{\tabcolsep}{4pt}",
        r"\begin{tabularx}{\columnwidth}{>{\raggedright\arraybackslash}Xrrrrr}",
        r"\toprule",
        r"\rowcolor{ResultHeader}",
        r"& Reference & \multicolumn{2}{c}{Savings\ourplan{} (ms)} & \multicolumn{2}{c}{Wins}\\",
        r"\cmidrule(lr){3-4}\cmidrule(l){5-6}",
        r"Input & (ms) & Products & Application & P & A \\ \midrule",
    ]
    for i, (case, name) in enumerate(ORDER):
        full, app_diff = comparisons(rows[case], lambda run: run.total)
        _, prod_diff = comparisons(rows[case], summed_products)
        if i > 0 and i % 2 == 0:
            lines.append(r"\addlinespace[1pt]")
        lines.append(rf"\rowcolor{{Result{family_colors[i // 2]}}}")
        values = [name, f"{median(full):,.1f}", savings(prod_diff),
                  savings(app_diff), str(sum(d > 0 for d in prod_diff)),
                  str(sum(d > 0 for d in app_diff))]
        lines.append(" & ".join(values) + r" \\")
    lines.extend([r"\bottomrule\end{tabularx}", r"\end{table}"])
    destination.write_text("\n".join(lines) + "\n")


def figure(rows, destination):
    import shutil
    import subprocess
    import tempfile

    source = [
        r"\documentclass[tikz,border=0bp]{standalone}",
        r"\usepackage[T1]{fontenc}\usepackage[tt=false,type1=true]{libertine}",
        r"\renewcommand{\familydefault}{\sfdefault}",
        r"\definecolor{product}{HTML}{215DB6}\definecolor{program}{HTML}{B75916}",
        r"\definecolor{grid}{HTML}{D2DFEE}\definecolor{ink}{HTML}{172D48}",
        r"\begin{document}\begin{tikzpicture}[x=1bp,y=1bp,text=ink,font=\fontsize{8.5}{10}\selectfont]",
        r"\useasboundingbox (0,0) rectangle (240,98);",
        r"\fill[product!7] (0,86) rectangle (240,98);",
        r"\fill[product!5] (0,25) rectangle (240,53);",
        r"\fill[program!8] (58,25) rectangle (73,83);",
        r"\fill[product] (47,92) circle[radius=1.8bp];",
        r"\node[anchor=west] at (50,92) {Products};",
        r"\fill[program] (102,94)--(104,90)--(100,90)--cycle;",
        r"\node[anchor=west] at (106,92) {Whole program};",
        r"\node[anchor=east] at (240,92) {\textbf{Median}};",
    ]
    def x(value):
        return 73 + value * 7.55

    for tick in (0, 5, 10, 15):
        line_color = "ink!70" if tick == 0 else "grid"
        source.append(rf"\draw[{line_color},line width=.5bp] ({x(tick):.2f},25)--({x(tick):.2f},83);")
        source.append(rf"\node at ({x(tick):.2f},17) {{{tick}}};")
    source.append(r"\node at (146,5) {Time saved relative to mixed rule (\%)};")
    for height, case in ((75,"BCSSTK13"), (43,"mcp250-1")):
        source.append(rf"\node[anchor=east] at (56,{height-5}) {{{case}}};")
        for shift, metric, color in ((0,summed_products,"product"), (11,lambda run: run.total,"program")):
            base, diff = comparisons(rows[case], metric)
            percents = [100*d/t for d,t in zip(diff, base)]
            center = height-shift
            for index, value in enumerate(percents):
                a, b = x(value), center + (index-3)*1.05
                if color == "product":
                    mark = rf"({a:.2f},{b:.2f}) circle[radius=1.55bp]"
                else:
                    mark = rf"({a:.2f},{b+1.8:.2f})--({a+1.7:.2f},{b-1.4:.2f})--({a-1.7:.2f},{b-1.4:.2f})--cycle"
                source.append(rf"\filldraw[fill={color},draw=white,line width=.18bp] {mark};")
            estimate = median(percents)
            a = x(estimate)
            source.append(rf"\draw[{color},line width=1.2bp] ({a:.2f},{center-4.6})--({a:.2f},{center+4.6});")
            source.append(rf"\node[anchor=east,text={color}] at (240,{center}) {{{estimate:.2f}\%}};")
    source.append(r"\end{tikzpicture}\end{document}")
    tex = destination.with_suffix(".tex")
    tex.write_text("\n".join(source) + "\n")
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["pdflatex", "-halt-on-error", "-interaction=batchmode",
                        f"-output-directory={tmp}", str(tex.resolve())], check=True)
        shutil.copyfile(Path(tmp) / destination.name, destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=HERE / "results/a100/raw")
    parser.add_argument("--paper", type=Path, default=OUTPUT)
    options = parser.parse_args()
    trials = measurements(options.raw)
    for subdir in ("sections", "figures"):
        (options.paper / subdir).mkdir(parents=True, exist_ok=True)
    table(trials, options.paper / "sections/table-selector-transfer.tex")
    figure(trials, options.paper / "figures/SC27-Fig09-Paired-Selector-Savings-Single-Column.pdf")
