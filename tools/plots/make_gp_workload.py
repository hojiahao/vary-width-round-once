"""Rebuild the venue's single-column Gaussian-process figure from the archived call records."""
import csv
import shutil
import statistics
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path


HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "experiments/results/timings" / "independent-gp"


def load_measurements():
    with (DATA / "timing.csv").open() as stream:
        rounds = defaultdict(dict)
        for row in csv.DictReader(stream):
            if row["mode"] == "instrumented":
                group = rounds[int(row["round"])]
                fold = int(row["fold"])
                if fold in group:
                    raise ValueError("duplicate fold time")
                group[fold] = int(row["inner_ns"]), int(row["wall_ns"])
    if sorted(rounds) != list(range(21)) or any(set(r) != {0, 1, 2} for r in rounds.values()):
        raise ValueError("expected 21 complete rounds containing three folds")
    shares = []
    for _, folds in sorted(rounds.items()):
        inners, totals = zip(*folds.values())
        shares.append(100 * sum(inners) / sum(totals))

    with (DATA / "plans.csv").open() as stream:
        plans = list(csv.DictReader(stream))
    cases = {f"fold{f}-call{c}" for f in range(3) for c in range(3)}
    if len(plans) != 9 or {r["case"] for r in plans} != cases:
        raise ValueError("expected all nine recorded kernel calls")
    savings = {}
    for policy in ("group8", "group32"):
        for suffix in ("", "_padded"):
            fixed = sum(int(r[policy + suffix]) for r in plans)
            uniform = sum(int(r["uniform" + suffix]) for r in plans)
            savings[policy, suffix] = 100 * (1 - fixed / uniform)
    return shares, savings


def build():
    shares, savings = load_measurements()
    icml = HERE.name == "analysis"
    name = ("ICML2027-Fig06-Gaussian-Process-Workload" if icml
            else "SC27-Fig08-Gaussian-Process-Workload-Single-Column")
    pdf_dir = HERE.parent if icml else HERE
    width = 234 if icml else 241.14749 * 72 / 72.27
    font = r"\usepackage{times}" if icml else r"\usepackage[tt=false,type1=true]{libertine}"
    lines = [r"\documentclass[border=0bp,tikz]{standalone}", r"\usepackage[T1]{fontenc}", font,
             r"\definecolor{ink}{HTML}{172D48}", r"\definecolor{blue}{HTML}{215DB6}",
             r"\definecolor{rust}{HTML}{B75916}", r"\definecolor{grid}{HTML}{D2DFEE}",
             r"\definecolor{slate}{HTML}{49607A}", r"\begin{document}",
             r"\begin{tikzpicture}[x=1bp,y=1bp,every node/.style={inner sep=0pt,text=ink,font=\sffamily\fontsize{9}{10}\selectfont}]",
             rf"\useasboundingbox (0,0) rectangle ({width},158);",
             rf"\foreach \yy in {{68,152}}{{\fill[blue!7] (0,\yy-5.8) rectangle ({width},\yy+5.8);}}"]

    def label(x, y, content, anchor="center"):
        lines.append(rf"\node[anchor={anchor}] at ({x:.2f},{y:.2f}) {{{content}}};")

    def line(x, y, xx, yy, style="grid,line width=.40bp"):
        lines.append(rf"\draw[{style}] ({x:.2f},{y:.2f}) -- ({xx:.2f},{yy:.2f});")

    def circle(x, y, color="blue"):
        lines.append(rf"\fill[{color}] ({x:.3f},{y:.3f}) circle[radius=1.65bp];")

    def square(x, y):
        lines.append(rf"\draw[fill=white,draw=rust,line width=.85bp] "
                     rf"({x-1.85:.3f},{y-1.85:.3f}) rectangle ({x+1.85:.3f},{y+1.85:.3f});")

    label(2,152,r"\textbf{A\quad CPU time in kernel products}","west")
    x0, xmax = 29, width - 8
    X = lambda r: x0 + (xmax - x0) * r / 20
    Y = lambda s: 100 + 18 * (s - 16)
    for percentage in (16,17,18):
        line(x0,Y(percentage),xmax,Y(percentage))
        label(x0-5,Y(percentage),str(percentage)+r"\%","east")
    med = statistics.median(shares)
    line(x0,Y(med),xmax,Y(med),"slate,line width=.8bp,dash pattern=on 3bp off 2bp")
    line(width-89,142,width-76,142,"slate,line width=.8bp,dash pattern=on 3bp off 2bp")
    label(width-72,142,rf"Median {med:.2f}\%","west")
    for r, share in enumerate(shares):
        circle(X(r),Y(share))
    for i in (1,6,11,16,21):
        label(X(i-1),93,str(i))
    label((x0+xmax)/2,83,"Timed round")

    label(2,68,r"\textbf{B\quad Work saved over the uniform plan}","west")
    circle(75,55)
    label(81,55,"Logical","west")
    square(134,55)
    label(140,55,"Tile-padded","west")
    left, right = 61, width-13
    xb = lambda v: left+(v+1)*(right-left)/6
    lines.append(rf"\fill[rust!6] ({left},21) rectangle ({xb(0)},47);")
    lines.append(rf"\fill[blue!4] ({xb(0)},21) rectangle ({right},47);")
    for tick in (-1,0,1,2,3,4,5):
        style = "slate,line width=.7bp" if tick == 0 else "grid,line width=.4bp"
        line(xb(tick),21,xb(tick),47,style)
        label(xb(tick),15,r"\textminus{}1" if tick == -1 else str(tick))
    for policy, desc, yp in [("group8","8-bit bins",41),("group32","32-bit bins",26)]:
        label(47,yp,desc,"east")
        xlog = xb(savings[policy,""])
        xpad = xb(savings[policy,"_padded"])
        line(xlog,yp,xpad,yp,"slate,line width=1bp")
        circle(xlog,yp)
        square(xpad,yp)
        label(xlog+5,yp,rf"\textcolor{{blue}}{{{savings[policy,'']:.2f}}}","west")
        value = savings[policy, "_padded"]
        sign = r"\textminus{}" if value < 0 else ""
        label(xpad-5,yp,rf"\textcolor{{rust}}{{{sign}{abs(value):.2f}}}","east")
    label((left+right)/2,5,r"Reduction from uniform (\%)")
    lines.extend([r"\end{tikzpicture}",r"\end{document}"])
    tex = HERE / (name + ".tex")
    tex.write_text("\n".join(lines) + "\n")
    with tempfile.TemporaryDirectory() as tmp:
        logfile = subprocess.run(["pdflatex", "-halt-on-error", "-interaction=nonstopmode", str(tex)],
                                 cwd=tmp, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if logfile.returncode:
            raise RuntimeError(logfile.stdout.decode(errors="replace")[-3000:])
        shutil.copy2(Path(tmp) / (name + ".pdf"), pdf_dir / (name + ".pdf"))


if __name__ == "__main__":
    build()
