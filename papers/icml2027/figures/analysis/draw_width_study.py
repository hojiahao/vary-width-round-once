"""Draw the B300 width-density sweep from the 24 validated per-input medians."""
import csv
from collections import defaultdict
from math import ceil, floor, isfinite

from draw_figures import DATA, circle, label, line, render


def diamond(x, y):
    return (rf"\draw[draw=ink,fill=white,line width=.7bp] ({x:.3f},{y+2.6:.3f}) "
            rf"-- ({x+2.6:.3f},{y:.3f}) -- ({x:.3f},{y-2.6:.3f}) "
            rf"-- ({x-2.6:.3f},{y:.3f}) -- cycle;")


def plot():
    with (DATA / "b300-width-density.csv").open(newline="") as stream:
        cases = list(csv.DictReader(stream))
    if len(cases) != 24 or len({r["case"] for r in cases}) != 24:
        raise ValueError("Expected all 24 distinct width-sweep inputs")
    groups = defaultdict(list)
    all_savings = []
    for case in cases:
        shape = int(case["m"]), int(case["n"]), int(case["k"])
        density = int(case["m"]) // int(case["wide_rows"])
        saving = 100 * (1 - float(case["group8_ms"]) / float(case["global_ms"]))
        logical = 100 * (1 - int(case["grouped_work"]) / int(case["uniform_work"]))
        if not all(isfinite(x) for x in (saving, logical)):
            raise ValueError(f"invalid saving for {case['case']}")
        groups[shape,density].append((int(case["seed"]),case["layout"],saving,logical))
        all_savings.extend([saving,logical])

    ymin = min(0, 10 * floor(min(all_savings) / 10))
    ymax = 10 * ceil(max(all_savings) / 10)
    def y(percent):
        return 36 + 69 * (percent-ymin)/(ymax-ymin)
    parts = [label(2, 140, r"\textbf{Reduction relative to uniform execution (\%)}", "anchor=west")]
    for panel, shape in enumerate([(1024,1024,8192), (4096,4096,256)]):
        left = 21 + panel*111
        header = rf"\textbf{{({chr(97+panel)})}}\enspace {shape[0]}\,\texttimes\,{shape[1]}"
        parts.append(label(left+44,126,header))
        parts.append(label(left+44,114,rf"$K={shape[2]}$"))
        x = [left + 12, left + 45, left + 78]
        step = 10 if ymax - ymin < 50 else 20
        for tick in range(ceil(ymin/step)*step, ymax+1, step):
            yy = y(tick)
            parts.append(line(left-2, yy, left+90, yy,
                              "slate,line width=.5bp" if tick == 0 else "grid,line width=.35bp"))
            if panel == 0:
                parts.append(label(left-5,yy,str(tick),"anchor=east"))
        work = []
        for xx,density in zip(x, (64,16,4)):
            points = sorted(groups[shape,density])
            if len(points)!=4 or len({(s,l) for s,l,_,_ in points})!=4:
                raise ValueError(f"missing seeds or layouts at {shape} {density}")
            levels={w for _,_,_,w in points}
            if len(levels)!=1:
                raise ValueError("seeds and layout must preserve work")
            work.append(levels.pop())
            parts.append(label(xx,29,"$1/" + str(density) + "$"))
            for offset, (_,_,saving,_) in zip((-5.4,-1.8,1.8,5.4),points):
                parts.append(circle(xx+offset,y(saving),1.55,"draw=blue,fill=blue,line width=.35bp"))
        for i in (0,1):
            parts.append(line(x[i],y(work[i]),x[i+1],y(work[i+1]),"ink,dash pattern=on 2.4bp off 2bp,line width=.7bp"))
        parts.extend(diamond(xx,y(v)) for xx,v in zip(x,work))
    parts.extend([label(117,17,r"Fraction of wide rows and columns"),
                  diamond(33,6.3),label(39,6.3,"Channel work","anchor=west"),
                  circle(124,6.3,1.65,"draw=blue,fill=blue,line width=.35bp"),
                  label(130,6.3,"B300 wall time","anchor=west")])
    render("ICML2027-Fig04-Width-Density-B300",148,parts)


if __name__ == "__main__":
    plot()
