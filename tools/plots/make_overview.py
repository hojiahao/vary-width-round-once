"""Extract all Figure 1 positions, medians and labels from the recorded rounds."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

here = Path(__file__).resolve().parent
data = here.parents[1] / "experiments/results/timings"

def records(path):
    with path.open(newline="") as source:
        return list(csv.DictReader(source))

def macro(name, value):
    return "\\def\\" + name + "{" + str(value) + "}"

order = 256
geometry = [r for r in records(data / "shapes.csv")
            if r["case"] == "s256_h16_scattered"]
rectangles = {(int(r["m"]), int(r["n"])): int(r["channels"])
              for r in geometry if r["method"] == "group8"}
narrow, wide = sorted({r for r, c in rectangles}, reverse=True)
assert narrow + wide == order and rectangles[narrow, wide] == rectangles[wide, narrow]
uniform = next(int(r["channels"]) for r in geometry if r["method"] == "global")
assert rectangles[wide, wide] == uniform
commands = [macro("orderN", order), macro("narrowN", narrow), macro("wideN", wide),
            macro("lowChannels", rectangles[narrow, narrow]),
            macro("midChannels", rectangles[narrow, wide]), macro("highChannels", uniform)]
rounds = defaultdict(dict)
for r in records(data / "a100-fixed.csv"):
    if r["method"] in ("global", "group8"):
        assert int(r["mismatches"]) == 0
        cell = rounds[r["case"], r["method"]]
        assert int(r["rep"]) not in cell
        cell[int(r["rep"])] = float(r["ms"])
ratio_marks = []
ratio_stems = []
for index, n in enumerate((256, 512, 1024)):
    case = f"s{n}_h{n // 16}_scattered"
    grouped, reference = rounds[case, "group8"], rounds[case, "global"]
    assert set(grouped) == set(reference) == set(range(9))
    ratios = [grouped[i] / reference[i] for i in sorted(reference)]
    for i, value in enumerate(ratios):
        ratio_marks.append(rf"\ratioPoint{{{index}}}{{{i}}}{{{value:.8f}}}")
    m = median(ratios)
    ratio_stems.append(rf"\ratioStem{{{index}}}{{{m:.8f}}}")
    ratio_marks.append(rf"\ratioMedian{{{index}}}{{{n}}}{{{m:.8f}}}{{{m:.2f}}}")
commands.append(macro("drawRatios", "%\n" + "\n".join(ratio_stems + ratio_marks)))
runs = records(data / "overview/PPE3594-timings.csv")
time_marks = []
for index, (method, label) in enumerate([("uniform", "Uniform"), ("group8", "8-bit bins"), ("group32", "32-bit bins")]):
    actual = [r for r in runs if r["case"] == "PPE3594" and r["method"] == method
              and int(r["round"]) > 0]  # The registered protocol excludes warm-up round zero.
    assert sorted(int(r["round"]) for r in actual) == list(range(1, 8))
    values = [float(r["total_ms"]) / 1000 for r in sorted(actual, key=lambda r: int(r["round"]))]
    for i, value in enumerate(values):
        time_marks.append(rf"\timePoint{{{index}}}{{{i}}}{{{value:.8f}}}")
    m = median(values)
    time_marks.append(rf"\timeMedian{{{index}}}{{{label}}}{{{m:.8f}}}{{{m:.3f}}}")
commands.append(macro("drawTimes", "%\n" + "\n".join(time_marks)))
(here / "panel-data.tex").write_text("\n".join(commands) + "\n")
