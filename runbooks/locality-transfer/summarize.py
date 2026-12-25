"""Validate the archived run and regenerate paired comparisons and Table 11."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

LABELS = {
    "uniform": "Uniform",
    "bins8": r"8-bit bins\ourplan{}",
    "bins32": r"32-bit bins\ourplan{}",
    "mixed": r"Mixed\ourplan{}",
    "calibrated": r"Calibrated\ourplan{}",
    "nearsum": "NearSum",
    "g15fast": "GEMMul8 15 fast",
    "g15accurate": "GEMMul8 15 accurate",
    "g20fast": "GEMMul8 20 fast",
    "g20accurate": "GEMMul8 20 accurate",
    "ozfp": "Oz-FP4 INT8",
    "ozfp_ldexp": r"\quad CUDA \texttt{ldexp}",
}
PRIMARY = ["ecg_mv_720", "ecg_mv_1440", "fiji_100", "fiji_200"]


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def paired(rows, cases, rounds, warmups):
    blocks = {}
    for row in rows:
        key = row["case"], int(row["round"])
        block = blocks.setdefault(key, {})
        if row["method"] in block or int(row["ns"]) <= 0:
            raise ValueError(f"Invalid timing or duplicate in {key}")
        block[row["method"]] = row
    for case, methods in cases.items():
        for rnd in range(1 - warmups, rounds + 1):
            block = blocks.pop((case, rnd))
            if set(block) != set(methods) or sorted(int(r["position"]) for r in block.values()) != list(range(len(methods))):
                raise ValueError(f"Incomplete round {case}/{rnd}")
            yield case, rnd, block
    if blocks:
        raise ValueError(f"Unknown rounds {list(blocks)}")


def analyze(path, inputs):
    meta = json.loads((path / "metadata.json").read_text())
    if set(inputs) != set(PRIMARY + ["ecg_counts_720", "ecg_counts_1440"]):
        raise ValueError("Unexpected workload set")
    product = {}
    signatures = {}
    passed = {name: set(LABELS) for name in inputs}
    rows = read_csv(path / "timings.csv")
    for name, rnd, block in paired(rows, dict.fromkeys(inputs, LABELS),
                                   meta["rounds"], meta["warmups"]):
        spec = inputs[name]
        for method, row in block.items():
            key = name, method
            mismatch = int(row["mismatches"])
            ok = row["sha256"] == spec["reference"]
            if int(row["outputs"]) != spec["outputs"] or not 0 <= mismatch <= spec["outputs"] or ok != (mismatch == 0):
                raise ValueError(f"Incorrect output counts for {key}")
            sig = mismatch, row["sha256"], row["bin"]
            if signatures.setdefault(key, sig) != sig:
                raise ValueError(f"Output or selected bin changed for {key}")
            if not ok:
                passed[name].discard(method)
            if rnd > 0:
                product.setdefault(key, []).append(int(row["ns"]))
    if any("uniform" not in methods for methods in passed.values()):
        raise ValueError("Missing exact baseline")
    applications = {}
    readouts = {}
    rows = read_csv(path / "applications.csv")
    for name, rnd, block in paired(rows, {name: passed[name] for name in PRIMARY}, 7, 1):
        for method, row in block.items():
            result = row["readout"], row["statistic"]
            if row["product"] != inputs[name]["reference"] or readouts.setdefault(name, result) != result:
                raise ValueError(f"Application disagreement for {name}/{rnd}/{method}")
            if rnd > 0:
                applications.setdefault((name, method), []).append(int(row["ns"]))
    return product, signatures, applications


def tabulate(inputs, product, signatures, applications, output):
    with output.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["scope", "case", "method", "bin", "rounds", "outputs", "mismatches",
                         "median_ms", "median_paired_uniform_over_method", "wins_over_uniform"])
        for scope, times in (("product", product), ("application", applications)):
            for (name, method), series in sorted(times.items()):
                mismatch, _, plan = signatures[name, method]
                ratios = [a / b for a, b in zip(times[name, "uniform"], series)]
                writer.writerow([scope, name, method, plan, len(series), inputs[name]["outputs"], mismatch,
                                 f"{median(series)/1e6:.6f}", "" if mismatch else f"{median(ratios):.6f}",
                                 "" if mismatch else sum(x > 1 for x in ratios)])


def table_rows(inputs, product, signatures):
    yield r"""% Regenerate with runbooks/locality-transfer/summarize.py.
\begin{tabularx}{\columnwidth}{>{\raggedright\arraybackslash}Xrrrr}
\toprule
\rowcolor{ResultHeader}
\textbf{A}~~Wide kernel & \multicolumn{2}{c}{ECG window} & \multicolumn{2}{c}{Diffusion scale} \\
\cmidrule(lr){2-3}\cmidrule(l){4-5}
Method & 2 s & 4 s & 100 km & 200 km \\
\midrule"""
    fastest = {case: min(median(product[case, key]) for key in LABELS if not signatures[case, key][0])
               for case in PRIMARY}
    for key, label in LABELS.items():
        if key in ("nearsum", "g15fast", "ozfp"):
            yield r"\midrule"
        if key in ("bins8", "bins32", "mixed", "calibrated"):
            yield r"\rowcolor{ResultBlue}"
        elif key.startswith(("g15", "g20")):
            yield r"\rowcolor{ResultViolet}"
        elif key.startswith("ozfp"):
            yield r"\rowcolor{ResultSand}"
        cells = [label]
        for case in PRIMARY:
            errors = signatures[case, key][0]
            if errors:
                cells.append(rf"\differs{{{100 * errors / inputs[case]['outputs']:.2f}}}")
            else:
                elapsed = median(product[case, key])
                cell = f"{elapsed / 1e6:.2f}"
                cells.append(r"\textbf{" + cell + "}" if elapsed == fastest[case] else cell)
        yield " & ".join(cells) + r" \\"
    yield r"\bottomrule\end{tabularx}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("measurements", type=Path)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--tex", type=Path)
    args = parser.parse_args()
    inputs = json.loads((args.measurements / "inputs.json").read_text())
    product, signatures, apps = analyze(args.measurements, inputs)
    tabulate(inputs, product, signatures, apps, args.summary)
    rows = "\n".join(table_rows(inputs, product, signatures)) + "\n"
    if args.tex:
        args.tex.write_text(rows)
    print(rows, end="")


if __name__ == "__main__":
    main()
