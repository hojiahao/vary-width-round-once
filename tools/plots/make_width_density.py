"""Plot paired B300 runtime and logical operation savings against wide-index density."""
import csv
from collections import defaultdict

from matplotlib.lines import Line2D
from make_figures import BLUE, FAST, GRID, HERE, INK, ORANGE, plt
from statistics import median


def plot():
    path = HERE.parents[1] / "experiments/results/timings/width-study/b300-width-density.csv"
    with path.open(newline="") as source:
        inputs = list(csv.DictReader(source))
    if len(inputs) != 24 or len({r["sha256"] for r in inputs}) != 24:
        raise ValueError("expected 24 distinct inputs")
    cells = defaultdict(list)
    for row in inputs:
        m, k = int(row["m"]), int(row["k"])
        denom = m // int(row["wide_rows"])
        work = 100*(1-int(row["grouped_work"])/int(row["uniform_work"]))
        wall = 100*(1-float(row["group8_ms"])/float(row["global_ms"]))
        cells[(m,k),denom].append((row["seed"], row["layout"], work, wall))
    fig, axes = plt.subplots(1,2,sharey=True,figsize=(241.14749/72.27,2.05))
    fig.subplots_adjust(left=.104, right=.983, top=.750, bottom=.313, wspace=.16)
    for ax, panel, shape in zip(axes, ("A","B"), ((1024,8192),(4096,256))):
        work = []
        for pos, denom in enumerate((64,16,4)):
            values = sorted(cells[shape,denom])
            if len({(s,l) for s,l,w,t in values})!=4 or len({w for _,_,w,_ in values})!=1:
                raise ValueError(f"incomplete cell {shape} {denom}")
            work.append(values[0][2])
            wall = [v[3] for v in values]
            ax.plot([pos+d for d in (-.16,-.053,.053,.16)], [v[3] for v in values],
                    color=BLUE, marker="o", markersize=3.2, linestyle="none", markeredgewidth=.45)
            if pos in (0, 2):
                ax.text(pos, min(min(wall),work[-1])-10, f"{median(wall):.1f}\\%",
                        color=BLUE, fontsize=7.6, weight="bold", ha="center", va="center")
        ax.axvspan(.56, 1.44, color=FAST, zorder=0, linewidth=0)
        ax.plot([0,1,2],work,linestyle=(0,(3,2)),color=ORANGE,linewidth=.90,marker="D",
                markeredgewidth=.75,markersize=3.5,markerfacecolor="white")
        ax.set_xticks([0,1,2],["1/64","1/16","1/4"])
        ax.set_xlim(-.43,2.45)
        ax.set_ylim(-1,64)
        ax.set_yticks([0,20,40,60])
        ax.grid(axis="y",color=GRID,linewidth=.45)
        ax.set_axisbelow(True)
        ax.tick_params(axis="both",length=0, pad=2)
        for side in ("left","bottom"):
            ax.spines[side].set_visible(False)
        ax.set_title(f"{panel}    {shape[0]} × {shape[0]}\nK = {shape[1]}",
                     fontsize=8.5,weight="bold",pad=3.2,linespacing=1.04)
    fig.text(.04,.947,r"Savings relative to uniform execution (\%)",fontsize=9,weight="bold")
    fig.text(.53,.178,"Fraction of wide rows and columns",ha="center",fontsize=8)
    keys=[Line2D([],[],linestyle=(0,(3,2)),color=ORANGE,linewidth=.90,marker="D",markerfacecolor="white",
                 markeredgewidth=.75,markersize=3.5,label="Channel work"),
          Line2D([],[],linestyle="none",color=BLUE,marker="o",markersize=3,label="B300 wall time")]
    fig.legend(handles=keys,ncol=2,loc="lower center",bbox_to_anchor=(.51,.005),
               frameon=False,handlelength=1.25,columnspacing=1.0,fontsize=8.5)
    fig.savefig(HERE/"SC27-Fig07-Width-Density-B300-Single-Column.pdf",dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    with plt.rc_context():
        plot()
