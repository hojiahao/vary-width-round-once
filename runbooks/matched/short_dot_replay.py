"""Grouped cross-fitting for a short-dot override of the three-plan histogram.

The archived checker recomputes all medians and choices from paired A100 calls.
Replay prices every decision at its selected fixed-plan median. Only methods
already timed on the GPU have a separate observed end-to-end column.
"""
import argparse
import csv
from collections import Counter, defaultdict
from decimal import Decimal
from hashlib import sha256
from math import ceil
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_matched import write_csv

ARCHIVE = HERE.parents[2] / "data/experiments/results/sc27-a100-selector-20261223"
FIXED = ("global", "group8", "group32")
MEASURED = (*FIXED, "width", "auto_hist", "auto_hist32")
MODES = ("shape", "family", "both", "generator", "other_suite")


def read_archive(root):
    # The original checker validates data and source manifests, round order,
    # fixed-plan choices, agreement, and per-case medians against rounds.csv.
    for filename, digest in (
        ("check.py", "f2a415617902cf4bf194827f002c94f0be892aabd81a0272f8086544eae91717"),
        ("data.sha256", "3bed6548b071a61ee5531dc9b21747060632f591a99113a5d6d263113a0825e6"),
    ):
        if sha256((root / filename).read_bytes()).hexdigest() != digest:
            raise ValueError(f"unexpected archive file {filename}")
    checked = subprocess.check_output([sys.executable, "-IB", str(root / "check.py")])
    if checked != (root / "check.txt").read_bytes():
        raise ValueError("archive audit differs from its recorded output")
    cases = []
    for suite in ("baseline51", "new60", "real7"):
        with (root / suite / "case-medians.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                m, n, k = (int(row[x]) for x in "mnk")
                family = row["distribution"]
                row.update(suite=suite, k=k, uniform_q=int(row["uniform_q"]),
                           shape=f"{min(m, n)}x{max(m, n)}x{k}",
                           family="rare" if family in ("rare_a", "rare_b") else family)
                for name in (*MEASURED, "best3"):
                    row[name + "_ms"] = Decimal(row[name + "_ms"])
                cases.append(row)
    if len({r["case"] for r in cases}) != len(cases):
        raise ValueError("duplicate input across suites")
    return cases


def eligible(row):
    return row["auto_hist32_selected"] == "global" and row["k"] <= 256 and row["uniform_q"] > 0


def fit(training):
    # Minimize the sum of training medians. Every other case contributes
    # a constant. Exact ties favor fewer overrides, including no override.
    delta_by_q = defaultdict(Decimal)
    for row in training:
        if eligible(row):
            delta_by_q[row["uniform_q"]] += row["group32_ms"] - row["global_ms"]
    best = delta = Decimal(0)
    cutoff = 0
    for q in sorted(delta_by_q, reverse=True):
        delta += delta_by_q[q]
        if delta < best:
            cutoff, best = q, delta
    return cutoff


def select(histogram32, k, uniform_q, cutoff):
    if histogram32 == "global" and 0 < k <= 256 and cutoff > 0 and uniform_q >= cutoff:
        return "group32"
    return histogram32


def fold_key(row, mode):
    if row["suite"] == "real7":
        return ("real7",)
    if mode == "other_suite":
        return (row["suite"],)
    if mode == "both":
        return row["shape"], row["family"]
    if mode == "generator":
        # All four new non-Gaussian distributions use the same random
        # significands and explicitly force endpoints of an exponent range.
        if row["family"] in ("rare", "quarter", "staircase"):
            return ("forced_endpoints",)
        return (row["family"],)
    return (row[mode],)


def cross_fit(cases):
    synthetic = [r for r in cases if r["suite"] != "real7"]
    folds = []
    decisions = {}
    for mode in MODES:
        groups = defaultdict(list)
        for row in cases:
            groups[fold_key(row, mode)].append(row)
        for key, test in sorted(groups.items()):
            if key == ("real7",):
                # Both data sources, all views and both pixel products stay out.
                train = synthetic
            elif mode == "both":
                # Exclude the union, test the intersection.
                train = [r for r in synthetic if r["shape"] != key[0] and r["family"] != key[1]]
            else:
                train = [r for r in synthetic if fold_key(r, mode) != key]
            if {r["sha256"] for r in train} & {r["sha256"] for r in test}:
                raise ValueError(f"shared input in {mode} fold {key}")
            cutoff = fit(train)
            folds.append(dict(mode=mode, held_out="/".join(key), train=len(train),
                              train_eligible=sum(map(eligible, train)), cutoff=cutoff, test=len(test)))
            for row in test:
                plan = select(row["auto_hist32_selected"], row["k"], row["uniform_q"], cutoff)
                decisions[row["case"], mode] = (cutoff, plan)
    if len(decisions) != len(cases) * len(MODES):
        raise ValueError("incomplete out-of-fold predictions")
    return folds, decisions


def check_header(cases, decisions):
    # Type-check the standalone C++17 selector and every predicted plan on CPU.
    checks = {("global", 256, 25, 25, "group32"), ("global", 257, 25, 25, "global"),
              ("global", 256, 24, 25, "global"), ("global", 256, -1, 25, "global"),
              ("global", 256, 54, 0, "global"), ("group8", 256, 54, 25, "group8")}
    for row in cases:
        for mode in MODES:
            cutoff, plan = decisions[row["case"], mode]
            checks.add((row["auto_hist32_selected"], row["k"], row["uniform_q"], cutoff, plan))
    lines = ['#include "short_dot_selector.hpp"', "enum class Plan { global, group8, group32 };"]
    for hist, k, q, cutoff, plan in sorted(checks):
        lines.append(f"static_assert(ozbench::short_dot_plan(Plan::{hist}, {k}, {q}, {cutoff})"
                     f" == Plan::{plan});")
    calibrated = fit([r for r in cases if r["suite"] != "real7"])
    lines.append(f"static_assert(ozbench::short_dot_q_cutoff == {calibrated});")
    include = HERE.parents[1] / "src/cuda"
    subprocess.run(["g++", "-std=c++17", "-fsyntax-only", "-I", str(include), "-x", "c++", "-"],
                   input="\n".join(lines), text=True, check=True)


def case_record(row, decisions):
    result = {key: row[key] for key in ("suite", "case", "m", "n", "k", "uniform_q")}
    result.update(shape_key=row["shape"], family_key=row["family"])
    for method in MEASURED:
        result[method] = row[method + "_selected"]
        result[method + "_observed_ms"] = row[method + "_ms"]
    result["oracle"] = min(FIXED, key=lambda p: row[p + "_ms"])
    for mode in MODES:
        result[mode + "_cutoff"], result[mode] = decisions[row["case"], mode]
    for method in (*MEASURED, *MODES, "oracle"):
        result[method + "_ms"] = row[result[method] + "_ms"]
    return result


def summarize(label, rows, method):
    times = [r[method + "_ms"] for r in rows]
    total = sum(times)
    observed = sum(r[method + "_observed_ms"] for r in rows) if method in MEASURED else ""
    losses = [t - r["oracle_ms"] for r, t in zip(rows, times)]
    regrets = [100 * x / r["oracle_ms"] for r, x in zip(rows, losses)]
    vs32 = [100 * (t - r["group32_ms"]) / r["group32_ms"] for r, t in zip(rows, times)]
    counts = Counter(r[method] for r in rows)
    baseline = sum(r["group32_ms"] for r in rows)
    worst = regrets.index(max(regrets))
    return dict(subset=label, n=len(rows), policy=method, replay_ms=total, observed_ms=observed,
                plans="/".join(str(counts[p]) for p in FIXED),
                saved_vs32_pct=round(100 * (baseline - total) / baseline, 5),
                worst_vs32_pct=round(max(vs32), 5), gap_oracle_ms=sum(losses),
                p95_oracle_pct=round(sorted(regrets)[ceil(.95 * len(rows)) - 1], 5),
                above10=sum(x > 10 for x in regrets), worst_oracle_pct=round(max(regrets), 5),
                max_loss_ms=max(losses), worst_case=rows[worst]["case"] if regrets[worst] else "")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--output", type=Path, required=True, help="fresh directory")
    args = parser.parse_args()
    cases = read_archive(args.archive.resolve())
    folds, decisions = cross_fit(cases)
    check_header(cases, decisions)
    records = [case_record(r, decisions) for r in cases]
    subsets = defaultdict(list)
    for row in records:
        suite = row["suite"]
        subsets["all"].append(row)
        subsets[suite].append(row)
        if suite == "new60":
            subsets["new_short" if row["k"] <= 256 else "new_long"].append(row)
            subsets["new_shape/" + row["shape_key"]].append(row)
            subsets["new_family/" + row["family_key"]].append(row)
    summary = [summarize(label, rows, method) for label, rows in subsets.items()
               for method in (*MEASURED, *MODES, "oracle")]
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        stage = Path(tmp) / "replay"
        stage.mkdir()
        write_csv(stage / "folds.csv", folds)
        write_csv(stage / "decisions.csv", records)
        write_csv(stage / "summary.csv", summary)
        if args.output.exists():
            parser.error("output directory already exists")
        stage.rename(args.output)
    print(f"{len(cases)} audited inputs, {len(folds)} folds, C++17 decisions verified.")
    for row in summary:
        if "/" not in row["subset"] and row["policy"] == "both":
            print(row["subset"], row["replay_ms"], "ms", row["saved_vs32_pct"], "% saved vs 32")


if __name__ == "__main__":
    main()
