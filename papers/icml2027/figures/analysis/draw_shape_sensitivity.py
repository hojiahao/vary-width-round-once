"""Plot the effect of dropping one geometry from the 51-input timing suite."""

import csv
import math
from collections import defaultdict
from statistics import median

from draw_figures import DATA, circle, label, line, render


def measured_inputs():
    """Return one pair of measured median times for each distinct input."""
    samples = defaultdict(lambda: defaultdict(dict))
    shapes = {}
    for filename in ("auto-v1.csv", "auto-v2.csv", "auto-shape.csv"):
        with (DATA / filename).open(newline="") as stream:
            for row in csv.DictReader(stream):
                case, method = row["case"], row["method"]
                if method not in ("group32", "auto"):
                    continue
                shape = tuple(int(row[axis]) for axis in ("m", "n", "k"))
                if shapes.setdefault(case, shape) != shape:
                    raise ValueError(f"Shape changed between measurements for {case}")
                times = samples[case][method]
                rep = int(row["rep"])
                value = float(row["ms"])
                if rep in times or not math.isfinite(value) or value <= 0:
                    raise ValueError(f"Invalid measurement for {case}, {method}, round {rep}")
                times[rep] = value

    if len(shapes) != 51 or len(set(shapes.values())) != 10:
        raise ValueError("Expected 51 cases spanning ten shapes")
    result = []
    for case, methods in samples.items():
        if any(methods[method].keys() != set(range(11)) for method in ("group32", "auto")):
            raise ValueError(f"Missing paired measurement for {case}")
        result.append((shapes[case], median(methods["group32"].values()), median(methods["auto"].values())))
    return result


def time_saved(inputs):
    baseline = math.fsum(fixed for _, fixed, _ in inputs)
    selector = math.fsum(auto for _, _, auto in inputs)
    return 100 * (baseline - selector) / baseline


def plot():
    inputs = measured_inputs()
    full = time_saved(inputs)
    shapes = {shape for shape, _, _ in inputs}
    without_shape = {shape: time_saved([row for row in inputs if row[0] != shape]) for shape in shapes}

    def x(percent):
        return 103 + (percent + 0.5) * 72

    parts = [
        label(2, 154, r"\textbf{Shape omitted} $(M\!\times\!N\!\times\!K)$", "anchor=west"),
        label(164, 154, r"\textbf{Time saved (\%)}"),
    ]
    for tick in (-0.5, 0, 0.5, 1):
        style = "ink,line width=.65bp" if tick == 0 else "grid,line width=.35bp"
        # The full-suite reference lies almost exactly at the 0.5% tick.
        if tick != 0.5:
            parts.append(line(x(tick), 23, x(tick), 146, style))
        tick_text = str(tick) if tick >= 0 else r"$-0.5$"
        parts.append(label(x(tick), 17, tick_text))
    parts.append(line(x(full), 23, x(full), 146, "slate,densely dashed,line width=.65bp"))
    for index, (shape, value) in enumerate(sorted(without_shape.items(), key=lambda item: -item[1])):
        y = 140 - 12.3 * index
        description = r"\,\texttimes\,".join(str(v) for v in shape)
        parts.append(label(2, y, description, "anchor=west"))
        parts.append(line(x(0), y, x(value), y, "blue!52,line width=.7bp"))
        fill = "white" if value < 0 else "blue"
        parts.append(circle(x(value), y, 2.15, f"draw=blue,fill={fill},line width=.75bp"))
    parts.extend([
        line(66, 5, 80, 5, "slate,densely dashed,line width=.7bp"),
        label(84, 5, rf"All 51 inputs ({full:.3f}\%)", "anchor=west"),
    ])
    render("ICML2027-Fig03-Shape-Sensitivity", 161, parts)
    return full, without_shape


if __name__ == "__main__":
    plot()
