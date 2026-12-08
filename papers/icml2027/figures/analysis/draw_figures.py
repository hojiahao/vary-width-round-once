"""Generate the single-column timing figure from the paired GPU measurements."""
import csv
import shutil
import statistics
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
WIDTH = 234.0  # 3.25 inches, the ICML single-column width, in PDF points.
PREAMBLE = r"""\documentclass[border=0bp,tikz]{standalone}
\usepackage[T1]{fontenc}
\usepackage{times}
\definecolor{ink}{HTML}{23313A}
\definecolor{blue}{HTML}{17618C}
\definecolor{slate}{HTML}{637680}
\definecolor{grid}{HTML}{D3DADD}
\begin{document}
\begin{tikzpicture}[x=1bp,y=1bp,every node/.style={inner sep=0pt,text=ink,font=\fontsize{9}{10}\selectfont}]
"""


def line(x, y, xx, yy, style):
    return rf"\draw[{style}] ({x:.3f},{y:.3f}) -- ({xx:.3f},{yy:.3f});"


def label(x, y, text, style=""):
    return rf"\node[{style}] at ({x:.3f},{y:.3f}) {{{text}}};"


def circle(x, y, radius, style):
    return rf"\path[{style}] ({x:.3f},{y:.3f}) circle[radius={radius}bp];"


def render(name, height, parts):
    content = [PREAMBLE, rf"\useasboundingbox (0,0) rectangle ({WIDTH},{height});",
               *parts, r"\end{tikzpicture}", r"\end{document}"]
    tex = HERE / (name + ".tex")
    tex.write_text("\n".join(content) + "\n")
    with tempfile.TemporaryDirectory() as work:
        command = ["pdflatex", "-halt-on-error", "-interaction=nonstopmode",
                   "-output-directory=" + work, str(tex)]
        result = subprocess.run(command, cwd=work, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(result.stdout[-3500:])
        shutil.copy(Path(work) / (name + ".pdf"), HERE.parent)


def rectangular_timings():
    times = defaultdict(lambda: defaultdict(dict))
    policies = ("global", "group8", "group32", "auto")
    for filename in ("auto-v1.csv", "auto-v2.csv", "auto-shape.csv"):
        with (DATA / filename).open() as stream:
            for row in csv.DictReader(stream):
                rounds = times[row["case"]][row["method"]]
                rep = int(row["rep"])
                if rep in rounds:
                    raise ValueError(f"Duplicate round for {row['case']} / {row['method']}")
                rounds[rep] = float(row["ms"])
    families = {"plain": [], "rowscaled": [], "sparsehard": []}
    totals = dict.fromkeys(policies, 0.0)
    for case, methods in times.items():
        if methods.keys() != totals.keys() or any(
            rounds.keys() != set(range(11)) for rounds in methods.values()
        ):
            raise ValueError(f"Incomplete four-policy timing for {case}")
        medians = {method: statistics.median(rounds.values()) for method, rounds in methods.items()}
        families[case.partition("_")[0]].append(medians["global"] / medians["group8"])
        for method, median in medians.items():
            totals[method] += median
    if list(map(len, families.values())) != [17] * 3:
        raise ValueError("Expected 17 cases per family")
    return families, totals


def plot_rectangles():
    families, totals = rectangular_timings()
    x = lambda ratio: 69 + (ratio - 0.65) * 88
    parts = [label(2, 191, r"\textbf{(a)\enspace Grouping speedup by input}", "anchor=west")]
    parts.append(label(231, 191, r"$1$ = equal time", "anchor=east"))
    for tick in [0.75, 1, 1.5, 2, 2.4]:
        xx = x(tick)
        parts.extend([line(xx, 111, xx, 181, "ink,dash pattern=on 2.3bp off 2bp,line width=.55bp" if tick == 1 else "grid,line width=.3bp"),
                      label(xx, 104, f"{tick:g}")])
    for family, title, y in [("plain", "Normal", 169), ("rowscaled", "Row-scaled", 146),
                             ("sparsehard", "Few wide", 123)]:
        values = families[family]
        parts.append(label(2, y, title, "anchor=west"))
        # Place dots at their exact x values and separate neighbors vertically.
        placed = []
        for value in sorted(values):
            xx = x(value)
            for offset in (0, 3.4, -3.4, 6.8, -6.8, 10.2, -10.2, 13.6, -13.6):
                yy = y + offset
                if all((xx-u)**2+(yy-v)**2 >= 3.1**2 for u, v in placed):
                    break
            else:
                raise ValueError(f"No space to display all observations for {family}")
            placed.append((xx, yy))
            parts.append(circle(xx, yy, 1.45, "draw=blue,fill=blue!28,line width=.52bp"))
        med = x(statistics.median(values))
        parts.append(line(med, y-10.5, med, y+10.5, "ink,line width=.95bp"))
    parts.append(label(146, 93, "Uniform time / 8-bit-bin time"))

    parts.append(label(2, 75, r"\textbf{(b)\enspace Total time for 51 products}", "anchor=west"))
    x_ms = lambda ms: 69 + ms * 0.47
    for tick in (0, 100, 200, 300):
        xx = x_ms(tick)
        parts.extend([line(xx, 22, xx, 67, "grid,line width=.4bp"), label(xx, 15, str(tick))])
    for method, title, y in [("global", "Uniform", 63), ("group8", "8-bit bins", 51),
                             ("group32", "32-bit bins", 39), ("auto", "Selector", 27)]:
        ms = totals[method]
        end = x_ms(ms)
        color = "blue" if method == "auto" else "slate!78"
        parts.extend([label(2, y, title, "anchor=west"),
                      rf"\path[fill={color}] (69,{y-2.7}) rectangle ({end:.4f},{y+2.7});",
                      label(end+3, y, f"{ms:.2f}", "anchor=west,fill=white")])
    parts.append(label(141, 6.25, "Cumulative time (ms)"))
    render("ICML2027-Fig02-Grouping-by-Input", 196, parts)


if __name__ == "__main__":
    plot_rectangles()
