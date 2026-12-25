"""Build Figure 11 from the block-gate and matched-library A100 trials."""
import argparse
import csv
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("results", type=Path, help="Directory containing block56 and joint56")
root = parser.parse_args().results
out = Path(__file__).with_name("SC27-Fig11-Hybrid-Regions-Double-Column.tex")


def read(path):
    with (root / path).open(newline="") as source:
        return list(csv.DictReader(source))


gate = read("block56/case-medians.csv")
joint = read("joint56/summary.csv")
cases = {row["case"] for row in gate}
assert len(cases) == len(gate) == 56
assert cases == {row["case"] for row in joint}
lines = [r"""\documentclass[tikz,border=1bp]{standalone}
\usepackage[T1]{fontenc}
\usepackage[tt=false,type1=true]{libertine}
\renewcommand{\familydefault}{\sfdefault}
\definecolor{ink}{HTML}{18304B}
\definecolor{grid}{HTML}{D3E0E9}
\definecolor{direct}{HTML}{106D6A}
\definecolor{coarse}{HTML}{335A9F}
\definecolor{gram}{HTML}{763F88}
\definecolor{lost}{HTML}{BB4319}
\begin{document}
\begin{tikzpicture}[x=1bp,y=1bp,font=\fontsize{8.2}{9.4}\selectfont,text=ink]
\fill[grid!52] (0,164) rectangle (253,179);
\fill[grid!52] (262,164) rectangle (507,179);
\node[anchor=west] at (2,171.5) {\bfseries A\quad Fastest path by input and inner dimension};
\node[anchor=west] at (264,171.5) {\bfseries B\quad Whole-product agreement and time};
\node[anchor=west] at (0,154) {Gain rate};
\node at (61,154) {Pair};
\node at (166,154) {Inner dimension $K$};
\node[anchor=west] at (0,141) {Bits};
\draw[grid] (0,134)--(253,134);
"""]
add = lines.append
shapes = sorted({(int(r["k"]), min(int(r["m"]), int(r["n"])),
                  max(int(r["m"]), int(r["n"]))) for r in gate})
assert len(shapes) == 7
codes = {"tiled": ("T", "direct"), "gram": ("G", "gram"),
         "group32": ("C", "coarse"), "global": ("U", "ink")}
for j, (k, small, large) in enumerate(shapes):
    x = 91 + 25 * j
    mark = r"$^\dagger$" if small != large else ""
    add(rf"\node at ({x},141) {{{k}{mark}}};")
hits = 0
for i, (prob, kind, side) in enumerate(
        (p, t, b) for p in ("p125", "p500") for t in ("integer", "dyadic") for b in (0, 1)):
    y = 126 - 13 * i
    if not side:
        label = ("1/8" if prob == "p125" else "1/2") + ("  ·  15" if kind == "integer" else "  ·  48")
        add(rf"\node[anchor=west] at (0,{y-6.5}) {{{label}}};")
    add(rf"\node at (61,{y}) {{{'B' if side else 'A'}}};")
    if side:
        add(rf"\draw[grid] (0,{y-6.5})--(253,{y-6.5});")
    for j, (k, small, large) in enumerate(shapes):
        x = 91 + 25 * j
        pair = ("gram", "rotated")[side] if small == large else ("tall", "wide")[side]
        row, = [r for r in gate if r["distribution"] == prob and
                r["representation"] == kind and r["pair"] == pair and int(r["k"]) == k]
        times = {m: float(row[m+"_ms"]) for m in ("global", "group32", "tiled")}
        if row["block_selected"] == "gram":
            times["gram"] = float(row["block_ms"])
        best = min(times, key=times.get)
        code, color = codes[best]
        hit = best == row["block_selected"]
        hits += hit
        edge = "draw=lost,line width=1bp" if not hit else "draw=none"
        add(rf"\path[fill={color}!12,{edge}] ({x-11.5},{y-5.5}) rectangle ({x+11.5},{y+5.5});")
        add(rf"\node[{color}] at ({x},{y}) {{\bfseries {code}}};")
add(r"""\node[anchor=west] at (0,17) {\textcolor{direct}{\bfseries T} Tiled \quad \textcolor{gram}{\bfseries G} Gram \quad \textcolor{coarse}{\bfseries C} Coarse bins};
\draw[lost,line width=1bp] (3,2) rectangle (12,9);
\node[anchor=west] at (15,5.5) {v2 selected a different path};
\foreach \t in {0,10,20,30,40}{
  \draw[grid] (296,{26+3*\t})--(490,{26+3*\t});
  \node[anchor=east] at (294,{26+3*\t}) {\t};
}
\foreach \n in {0,14,28,42,56}{
  \draw[grid] ({296+194*\n/56},26)--({296+194*\n/56},146);
  \node at ({296+194*\n/56},17) {\n};
}
\node[rotate=90] at (269,86) {Total time (ms)};
\node at (393,5.5) {Products matching all bits (out of 56)};
""")
labels = {
    "native": ("DGEMM", "ink", 0),
    "dynamic_eager": ("Dynamic eager", "ink", 0),
    "fixed79_eager": ("Fixed 79 eager", "ink", 0),
    "g20fast": ("GEMMul8 fast", "lost", -4),
    "g20accurate": ("GEMMul8 accurate", "lost", 3),
    "hybrid": (r"Hybrid v1$^\star$", "direct", 3),
    "nearsum": ("NearSum", "coarse", -4),
}
for name, (label, color, offset) in labels.items():
    rows = [r for r in joint if r["method"] == name]
    assert len(rows) == len(cases) and {r["case"] for r in rows} == cases
    passed = sum(int(r["eligible"]) for r in rows)
    total = sum(float(r["median_ms"]) for r in rows)
    x, y = 296 + 194 * passed / 56, 26 + 3 * total
    anchor, shift = ("east", -3) if passed else ("west", 3)
    add(rf"\fill[{color}] ({x},{y}) circle[radius=2.5bp];")
    add(rf"\node[anchor={anchor},{color}] at ({x+shift},{y+offset}) {{{label}}};")
add(r"\end{tikzpicture}\end{document}")
out.write_text("\n".join(lines) + "\n")
print("v2 selected fastest available path", hits, "of", len(cases))
