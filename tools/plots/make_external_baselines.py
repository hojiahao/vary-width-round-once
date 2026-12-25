"""Plot paired A100 comparisons with cuOzBLAS NearSum for the 51 rectangular products."""

from collections import defaultdict
from statistics import median

from matplotlib.lines import Line2D

from make_figures import BLUE, FAST, GRID, HERE, INK, MUTED, ORANGE, SLOW, plt, timings


FAMILIES = (
    ("sparsehard", "Few wide\nindices"),
    ("rowscaled", "Row-scaled\nnormal"),
    ("plain", "Standard\nnormal"),
)
PLANS = (
    ("global", "Uniform", BLUE, "o", 0.19),
    ("group8", "8-bit bins", ORANGE, "s", -0.19),
)


def speedups():
    files = [f"external-rect/{split}.csv" for split in ("rect-v1", "rect-v2", "rect-shape-test")]
    times = timings(files, None, {"global", "group8", "ozblas_nearsum"}, 5)
    by_family = defaultdict(list)
    for case, rounds in sorted(times.items()):
        family = case.split("_", 1)[0]
        per_method = {
            method: median(cell[method] for cell in rounds.values())
            for method in ("global", "group8", "ozblas_nearsum")
        }
        by_family[family].append({
            method: per_method["ozblas_nearsum"] / per_method[method]
            for method, *_ in PLANS
        })
    if {f: len(v) for f, v in by_family.items()} != {f: 17 for f, _ in FAMILIES}:
        raise ValueError("Expected 17 matched rectangular inputs per family")
    return by_family


def plot(by_family):
    width = 241.14749 / 72.27
    fig, ax = plt.subplots(figsize=(width, 2.10))
    fig.subplots_adjust(left=.234, right=.86, bottom=.27, top=.84)
    ax.set_xscale("log", base=2)
    ax.set_xlim(.67, 10)
    ax.set_ylim(-.49, 2.49)
    ax.set_xticks([1, 2, 4, 8], ["1×", "2×", "4×", "8×"])
    ax.set_yticks([2, 1, 0], [label for _, label in FAMILIES])
    ax.tick_params(axis="y", length=0, pad=5, labelsize=8.5)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("NearSum time / plan time", labelpad=3)
    ax.grid(axis="x", linewidth=.5, color=GRID)
    ax.axhspan(.51, 1.49, color=FAST, zorder=0, linewidth=0)
    ax.axvspan(.67, 1, color=SLOW, zorder=0, linewidth=0)
    ax.axvline(1, color=MUTED, linewidth=.8, linestyle="--")
    for y in (.5, 1.5):
        ax.axhline(y, linewidth=.5, color=GRID)

    for row, (family, _) in enumerate(FAMILIES):
        cases = by_family[family]
        for method, _, color, marker, offset in PLANS:
            ratios = [case[method] for case in cases]
            center = 2 - row + offset
            # The same case receives the same small vertical offset in both plan rows.
            y = [center + .037 * ((i % 5) - 2) for i in range(len(cases))]
            ax.scatter(ratios, y, marker=marker, s=11,
                       facecolors=color if method == "global" else "white",
                       edgecolors=color, linewidths=.7, zorder=3)
            midpoint = median(ratios)
            ax.text(1.04, center, f"{midpoint:.2f}×", transform=ax.get_yaxis_transform(),
                    color=color, va="center", fontsize=8.3, weight="bold")
            ax.vlines(midpoint, center-.145, center+.145, colors="white",
                      linewidths=2.8, zorder=4)
            ax.vlines(midpoint, center-.145, center+.145, colors=INK,
                      linewidths=1.3, zorder=5)

    handles = [
        Line2D([], [], marker=marker, linestyle="none", markeredgecolor=color,
               markerfacecolor=color if method == "global" else "white", markersize=4.2, label=label)
        for method, label, color, marker, _ in PLANS
    ]
    handles.append(Line2D([], [], marker="|", linestyle="none", markersize=7.3,
                          markeredgewidth=1.55, color=INK, label="Median"))
    fig.legend(handles=handles, ncol=3, loc="upper center", bbox_to_anchor=(.52, 1.01),
               handlelength=1, handletextpad=.3, columnspacing=1.12, frameon=False)
    return fig


if __name__ == "__main__":
    with plt.rc_context():
        fig = plot(speedups())
        fig.savefig(HERE / "SC27-Fig05-External-Baselines-Single-Column.pdf")
        plt.close(fig)
