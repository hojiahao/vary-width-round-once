"""Rebuild the paired A100/H200/B300 figure from sums of verified per-input medians."""
import argparse
import csv
from pathlib import Path

from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from make_figures import BLUE, GRID, HERE, INK, ORANGE, plt

FAMILIES = (("all", "All inputs"), ("plain", "Standard normal"),
            ("rowscaled", "Row-scaled normal"), ("sparsehard", "Few wide indices"))
METHODS = (("global", "Uniform"), ("group8", "8-bit bins"),
           ("group32", "32-bit bins"), ("auto", "Selector"))
DEVICES = (("a100_ms", "A100", BLUE, "o"), ("h200_ms", "H200", "#167568", "^"),
           ("b300_ms", "B300", ORANGE, "s"))


def paired_rows(ax, labels, devices):
    count = len(labels)
    for row, label in enumerate(labels):
        y = count - row - 1
        for idx, (key, _, color, marker) in enumerate(DEVICES):
            ax.plot(devices[key][row], y + (.27, 0, -.27)[idx],
                    marker=marker, markerfacecolor="white" if key == "b300_ms" else color,
                    markeredgewidth=1.05, color=color, markersize=4.0, linestyle="none")
    ax.set_ylim(-.45, count-.55)
    ax.set_yticks(range(count-1, -1, -1), labels)
    ax.tick_params(axis="y", length=0, labelsize=8, pad=4)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", linewidth=.55, color=GRID)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))


def draw(source, dest):
    with source.open() as stream:
        rows = list(csv.DictReader(stream))
    lookup = {(r["family"], r["method"]):r for r in rows}
    required = {(f,m) for f,_ in FAMILIES for m,_ in METHODS}
    if len(lookup) != len(rows) or lookup.keys() != required:
        raise ValueError("incomplete device/plan table")
    for (family, _), row in lookup.items():
        if int(row["cases"]) != (51 if family == "all" else 17):
            raise ValueError("unexpected sample size")
    totals, savings = {}, {}
    for key, _, _, _ in DEVICES:
        totals[key] = [float(lookup["all", m][key]) for m, _ in METHODS]
        savings[key] = [100*(1-float(lookup[f, "auto"][key])/float(lookup[f,"group32"][key]))
                        for f, _ in FAMILIES]
    fig, (upper, lower) = plt.subplots(2,1,figsize=(241.14749/72.27,3.13))
    fig.subplots_adjust(left=.325, right=.96, top=.815, bottom=.13, hspace=.96)
    paired_rows(upper, [label for _, label in METHODS], totals)
    paired_rows(lower, [label for _, label in FAMILIES], savings)
    upper.set_xlim(0, max(max(times) for times in totals.values()) * 1.10)
    lower.set_xlim(-.6, 5.2)
    lower.set_xticks([0,1,2,3,4,5])
    lower.axvline(0, color=INK, linewidth=.7, zorder=1)
    upper.set_xlabel("Total product time (ms)", labelpad=1.5, fontsize=8.5)
    lower.set_xlabel(r"Time saved vs. 32-bit bins (\%)", labelpad=1.5, fontsize=8.5)
    for ax, title in ((upper, "A   All 51 products"),
                      (lower, "B   Frozen selector by input family")):
        ax.text(-.48, 1.13, title, transform=ax.transAxes,
                fontsize=9, weight="bold", ha="left")
    handles = [Line2D([], [], color=color, marker=marker, markersize=4.0, linestyle="none",
                      markerfacecolor="white" if marker == "s" else color, markeredgewidth=1.05,
                      label=label) for i, (_,label,color,marker) in enumerate(DEVICES)]
    fig.legend(handles=handles, ncol=3, frameon=False, loc="upper left",
               bbox_to_anchor=(.18,1.002), handletextpad=.12, columnspacing=1)
    fig.savefig(dest, dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE.parents[1]/"experiments/results/timings/cross-gpu/device-totals.csv")
    parser.add_argument("--output", type=Path, default=HERE/"SC27-Fig06-A100-H200-B300-Transfer-Single-Column.pdf")
    args = parser.parse_args()
    preamble = r"\usepackage[T1]{fontenc}\usepackage[tt=false,type1=true]{libertine}"
    with plt.rc_context({"font.family":"sans-serif", "pgf.preamble":preamble}):
        draw(args.input, args.output)
