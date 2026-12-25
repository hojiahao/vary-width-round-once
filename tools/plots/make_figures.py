"""Rebuild the manuscript figures from the recorded per-rectangle and per-round data."""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("pgf")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "experiments/results/timings"
INK = "#172D48"
MUTED = "#49607A"
BLUE = "#215DB6"
ORANGE = "#B75916"
GRID = "#D2DFEE"
FAST = "#EDF4FF"
SLOW = "#FFF3E8"

plt.rcParams.update({
    "pgf.texsystem": "pdflatex",
    "pgf.rcfonts": False,
    "savefig.dpi": 600,
    "font.size": 8.5,
    "axes.labelsize": 9,
    "axes.titlesize": 10,
    "axes.labelcolor": INK,
    "pgf.preamble": (r"\usepackage[T1]{fontenc}\usepackage[tt=false,type1=true]{libertine}"
                     r"\renewcommand{\familydefault}{\sfdefault}"),
    "axes.edgecolor": MUTED,
    "axes.linewidth": 0.65,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 3,
    "font.family": "sans-serif",
    "xtick.labelsize": 8.3,
    "ytick.labelsize": 8.3,
    "ytick.major.size": 3,
    "savefig.facecolor": "white",
})


def read_csv(path):
    with (RESULTS / path).open(newline="") as source:
        yield from csv.DictReader(source)


def timings(paths, cases, methods, n_rounds):
    """Keep each repetition's method times together, rejecting missing or duplicate cells."""
    by_case = defaultdict(lambda: defaultdict(dict))
    for path in paths:
        for row in read_csv(path):
            case, method = row["case"], row["method"]
            if (cases is not None and case not in cases) or method not in methods:
                continue
            cell = by_case[case][int(row["rep"])]
            if method in cell or int(row["mismatches"]):
                raise ValueError(f"Inconsistent timing record for {case}, {row['rep']}, {method}")
            cell[method] = float(row["ms"])
    for case, rounds in by_case.items():
        if len(rounds) != n_rounds or any(set(cell) != methods for cell in rounds.values()):
            raise ValueError(f"Incomplete paired rounds for {case}")
    return by_case


def opportunity(width, single):
    size = 256
    case = "s256_h16_scattered"
    grouped = {}
    for row in read_csv("shapes.csv"):
        if row["case"] != case:
            continue
        if row["method"] == "global":
            uniform = int(row["channels"])
        elif row["method"] == "group8":
            grouped[int(row["m"]), int(row["n"])] = int(row["channels"])
    wide, narrow = sorted({n for _, n in grouped})
    assert wide + narrow == size
    q_low, q_mid, q_high = grouped[narrow, narrow], grouped[wide, narrow], grouped[wide, wide]
    assert q_mid == grouped[narrow, wide] and q_high == uniform

    fig = plt.figure(figsize=(width, 4.80 if single else 2.53))
    panels = fig.subfigures(2, 1) if single else fig.subfigures(1, 2)
    left, right = panels
    left.text(.03, .96, "A    Channels per output", fontsize=10.5, weight="bold", va="top")
    right.text(.03, .96, "B    Grouped and uniform execution", fontsize=10.5, weight="bold", va="top")
    geo = left.add_axes([.054, .20, .430, .61])
    geo.set(xlim=(0, size), ylim=(0, size), aspect="equal")
    geo.set_xticks([])
    geo.set_yticks([])
    geo.set_axis_off()
    fills = {q_low: "#d7e9f1", q_mid: "#75a4bb", q_high: INK}
    for (m, n), q in grouped.items():
        x = narrow if n == wide else 0
        y = 0 if m == wide else wide
        geo.add_patch(Rectangle((x, y), n, m, facecolor=fills[q],
                                edgecolor="white", linewidth=.8))
    geo.add_patch(Rectangle((0, 0), size, size, fill=False, edgecolor=MUTED, linewidth=.7))
    geo.text(narrow / 2, wide + narrow * .60, f"{q_low} channels", color=INK, fontsize=12,
             ha="center", va="center", weight="bold")
    geo.text(narrow / 2, wide + narrow * .43, f"{narrow} × {narrow}", ha="center",
             va="center", fontsize=9)
    left.text(.268, .138, f"{size} × {size} output", ha="center", color=MUTED)
    for y, q, line in ((.70, q_mid, "One wide index"), (.48, q_high, "Two wide indices")):
        left.add_artist(Rectangle((.520, y-.012), .026, .036, transform=left.transSubfigure,
                                 facecolor=fills[q], edgecolor=MUTED, linewidth=.45))
        left.text(.564, y+.009, f"{q} channels", va="center", weight="bold", fontsize=9.4)
        left.text(.564, y-.055, line, color=MUTED, va="center")
    left.text(.520, .225, f"Uniform plan\n{uniform} channels throughout", va="center", linespacing=1.25)

    ax = right.add_axes([.212, .225, .740, .570])
    orders = [256, 512, 1024]
    cases = [f"s{n}_h{n // 16}_scattered" for n in orders]
    runs = timings(["a100-fixed.csv"], set(cases), {"global", "group8"}, 9)
    ax.axhline(1, color=MUTED, linewidth=.85, linestyle=(0, (3, 2)))
    ax.annotate("Equal time", (.35, 1), xytext=(0, 3), textcoords="offset points",
                fontsize=8.3, va="bottom", color=MUTED)
    for index, name in enumerate(cases):
        ratios = [r["group8"] / r["global"] for _, r in sorted(runs[name].items())]
        median = np.median(ratios)
        ax.vlines(index, 1, median, color="#a8b8c0", lw=1.2)
        offsets = np.linspace(-.087, .087, len(ratios))
        ax.scatter(index + offsets, ratios, s=13, color="#768B96", linewidths=0, zorder=3)
        ax.scatter(index, median, marker="D", s=23, color=BLUE, edgecolors="white",
                   linewidths=.5, zorder=4)
        ax.annotate(f"{median:.2f}×", (index, median),
                    xytext=(0, -15 if .8 < median < 1 else 7), textcoords="offset points",
                    ha="center", weight="bold", color=BLUE, fontsize=9)
    ax.set(xlim=(-.38, 2.38), ylim=(.58, 1.51), xticks=range(3),
           xticklabels=["256", "512", "1024"], xlabel="Square matrix order",
           yticks=[.6, .8, 1., 1.2, 1.4], ylabel="Grouped / uniform time")
    ax.set_yticklabels(["0.6", "0.8", "1.0", "1.2", "1.4"])
    return fig


def selection(width, single):
    methods = {"auto", "global", "group8", "group32"}
    paths = [f"buckets/auto-{batch}.csv" for batch in ["v1", "v2", "shape"]]
    rounds = timings(paths, None, methods, 11)
    by_family = defaultdict(list)
    for case, measures in rounds.items():
        medians = {m: np.median([r[m] for r in measures.values()]) for m in methods}
        ratios = {m: medians["auto"] / medians[m] for m in ("global", "group32")}
        by_family[case.split("_", 1)[0]].append(ratios)
    assert set(by_family) == {"plain", "rowscaled", "sparsehard"}
    assert all(len(cases) == 17 for cases in by_family.values())

    if single:
        fig, layout = plt.subplots(3, 2, figsize=(width, 4.63), sharex=True, sharey="col")
        axes = layout.T
        fig.subplots_adjust(left=.106, right=.980, bottom=.150, top=.80, wspace=.32, hspace=.56)
    else:
        fig, axes = plt.subplots(2, 3, figsize=(width, 2.83), sharex=True, sharey="row",
                                 gridspec_kw={"height_ratios": [1.25, 1.]})
        fig.subplots_adjust(left=.170, right=.987, bottom=.222, top=.850, wspace=.15, hspace=.30)
    if single:
        fig.text(.015, .976, "Selector wall time on 51 held-out products",
                 weight="bold", fontsize=10.5, va="top")
    families = [("plain", "Standard normal"), ("rowscaled", "Row-scaled normal"),
                ("sparsehard", "Few wide rows / columns")]
    rows = [("global", (.36, 1.10), [.4, .7, 1.], BLUE, "o"),
            ("group32", (.735, 1.085), [.8, .9, 1.], ORANGE, "s")]
    for col, (family, title) in enumerate(families):
        ordered = sorted(by_family[family], key=lambda case: case["global"], reverse=True)
        ranks = np.arange(1, len(ordered) + 1)
        if single:
            axes[0, col].text(0, 1.075, title, transform=axes[0, col].transAxes,
                              fontsize=9.2, ha="left", va="bottom", weight="bold")
        else:
            axes[0, col].set_title(title, fontsize=9.6, pad=6, color=INK, fontweight="bold")
        for row, (method, limits, ticks, color, marker) in enumerate(rows):
            ax = axes[row, col]
            values = [c[method] for c in ordered]
            ax.axhspan(limits[0], 1, color=FAST, zorder=0, linewidth=0)
            ax.axhspan(1, limits[1], color=SLOW, zorder=0, linewidth=0)
            ax.axhline(1, color=MUTED, ls=(0, (3, 2)), lw=.8, zorder=1)
            ax.vlines(ranks, 1, values, color=color, alpha=.57, linewidth=.95, zorder=2)
            ax.scatter(ranks, values, color=color, marker=marker, s=13, linewidth=.3, edgecolor="white", zorder=3)
            if not single:
                median_ratio = np.median(values)
                ax.text(.5, .12, f"Median {median_ratio:.3f}×", transform=ax.transAxes,
                        ha="center", va="center", color=INK, fontsize=8.4, weight="bold")
            ax.set(xlim=(.2, 17.8), ylim=limits, yticks=ticks, xticks=[1, 9, 17])
            ax.set_yticklabels([f"{tick:.1f}" for tick in ticks])
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="y", length=0, pad=3)
            if col and not single:
                ax.tick_params(labelleft=False)
            if (single and col < 2) or (not single and row == 0):
                ax.spines["bottom"].set_visible(False)
                ax.tick_params(axis="x", length=0)
    if single:
        centers = [axes[row, 0].get_position().x0 + axes[row, 0].get_position().width / 2
                   for row in range(2)]
        for x, label, color in zip(centers, ["Selector / uniform", "Selector / 32-bit bins"],
                                   [BLUE, ORANGE]):
            fig.text(x, .895, label, ha="center", color=color, fontsize=9, weight="bold")
        fig.text(.53, .040, "Input rank within family, ordered by gain over uniform",
                 ha="center", fontsize=8.5)
    else:
        for row, (label, color) in enumerate([("Selector /\nuniform", BLUE),
                                              ("Selector /\n32-bit bins", ORANGE)]):
            ax = axes[row, 0]
            ax.set_ylabel(label, rotation=0, ha="left", va="center", color=color,
                          fontsize=8.8, weight="bold")
            ax.yaxis.set_label_coords(-.62, .52)
        fig.text(.567, .044, "Input rank within family (decreasing selector / uniform time)",
                 ha="center", fontsize=9)
    return fig


def stage_profile(width):
    """Plot independently measured stage and wall-time medians for two profiled inputs."""
    from statistics import median

    cases = (
        ("sparsehard_4096x4096x256_s4986509", "Few wide indices", (0, 6, 12), 13.8),
        ("plain_1024x1024x8192_s4970671", "Standard normal", (0, 4, 8), 8.4),
    )
    columns = ("encode_ms", "int8_gemm_ms", "crt_scatter_ms", "profiled_wall_ms")
    labels = ("Encoding", "INT8 GEMM", "CRT / scatter", "Wall time")
    methods = ("global", "group8")
    stage_rows = {(row["case"], row["method"]): row
                  for row in read_csv("profile/stage-medians.csv")}
    raw = defaultdict(dict)
    for row in read_csv("profile/stage-raw.csv"):
        key, rep = (row["case"], row["method"]), int(row["rep"])
        if rep in raw[key]:
            raise ValueError(f"duplicate profile round {key}, {rep}")
        raw[key][rep] = row

    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(width, 1.97))
    fig.subplots_adjust(left=.245, right=.97, bottom=.26, top=.72, wspace=.15)
    y = np.arange(len(labels))[::-1]
    for ax, (case, title, ticks, xmax) in zip(axes, cases):
        data = {}
        for method in methods:
            key = (case, method)
            if int(stage_rows[key]["reps"]) != 5 or set(raw[key]) != set(range(5)):
                raise ValueError(f"incomplete profile rounds: {key}")
            values = [float(stage_rows[key][column]) for column in columns]
            for column, recorded in zip(columns, values):
                observed = median(float(row[column]) for row in raw[key].values())
                if abs(observed - recorded) > 5.1e-7:
                    raise ValueError(f"inconsistent profiling median: {key}, {column}")
            data[method] = values
        # Separate the endpoints vertically so coincident timings remain visible.
        offset = .10
        for row, uniform, grouped in zip(y, data["global"], data["group8"]):
            ax.plot([uniform, grouped], [row + offset, row - offset], lw=.9, color=MUTED)
        ax.scatter(data["global"], y + offset, label="Uniform", color=BLUE, marker="o", s=18, zorder=3)
        ax.scatter(data["group8"], y - offset, label="8-bit bins", edgecolors=ORANGE,
                   facecolors="white", linewidth=.95, marker="s", s=19, zorder=4)
        ax.axhspan(-.48, .45, color=FAST, zorder=0, linewidth=0)
        ax.grid(axis="x", linewidth=.45, color=GRID, linestyle=":")
        ax.set_axisbelow(True)
        ax.axhline(.52, color=GRID, lw=.6)
        ax.set(xticks=ticks, xlim=(-.3, xmax), yticks=y, ylim=(-.48, 3.4))
        saving = 100 * (1 - data["group8"][-1] / data["global"][-1])
        ax.text(.04, .12, f"{-saving:+.1f}\\%", transform=ax.transAxes,
                va="center", color=BLUE if saving > 0 else ORANGE, fontsize=8.1, weight="bold")
        ax.set_yticklabels(labels)
        ax.set_title(title, fontsize=9, pad=4, fontweight="bold", color=INK)
        ax.tick_params(axis="y", length=0, pad=2)
        ax.spines["left"].set_visible(False)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper center", bbox_to_anchor=(.55, 1.01),
               ncol=2, frameon=False, handlelength=1.1, handletextpad=.35,
               columnspacing=1.25, fontsize=8.5)
    fig.text(.59, .023, "Profiled time (ms)", fontsize=9, ha="center")
    return fig


if __name__ == "__main__":
    # Template column width measured after maketitle, converted from TeX points into inches.
    column_width = 241.14749 / 72.27
    with plt.rc_context():
        for single in (False, True):
            layout = "Single-Column" if single else "Double-Column"
            width = column_width if single else 7.0
            for plot, name in ((opportunity, "Fig01-Channel-Counts-and-Runtime"),
                               (selection, "Fig02-Selector-Runtime-by-Input")):
                fig = plot(width, single)
                fig.savefig(HERE / f"SC27-{name}-{layout}.pdf")
                plt.close(fig)

        fig = stage_profile(column_width)
        fig.savefig(HERE / "SC27-Fig04-Profiled-Stage-Times-Single-Column.pdf")
        plt.close(fig)
