"""Descriptive three-plan headroom and odd/even replay from factorial/rounds.csv.

Each input contributes its median product time. Cross-fitting holds out
repetitions of known inputs. It does not test generalization to new matrices
or include the expense of measuring candidate plans.
"""
from collections import Counter, defaultdict
import csv
from decimal import Decimal
from pathlib import Path
from statistics import median
import sys


FIXED = ("b4_global", "b4_group8", "b4_group32")
REPS = range(11)
EVEN = REPS[::2]
ODD = REPS[1::2]


def load(path):
    times = defaultdict(lambda: defaultdict(dict))
    selected = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            case, method, rep = row["case"], row["method"], int(row["rep"])
            if method not in (*FIXED, "b4"):
                continue
            if int(row["mismatches"]) or int(row["full_mismatches"]):
                raise ValueError(f"output mismatch at {case}/{method}/{rep}")
            ms = Decimal(row["ms"])
            if not ms.is_finite() or ms <= 0 or rep in times[case][method]:
                raise ValueError(f"invalid timing at {case}/{method}/{rep}")
            times[case][method][rep] = ms
            actual = "b4_" + row["selected"]
            expected = selected.setdefault(case, actual) if method == "b4" else method
            if actual != expected or actual not in FIXED:
                raise ValueError(f"inconsistent plan at {case}/{method}/{rep}")
    families = Counter(case.split("_")[0] for case in times)
    if families != {"plain": 17, "rowscaled": 17, "sparsehard": 17}:
        raise ValueError(f"unexpected families {families}")
    for case, plans in times.items():
        for method in (*FIXED, "b4"):
            if set(plans[method]) != set(REPS):
                raise ValueError(f"missing timing at {case}/{method}")
    return times, selected


def best(plans, fit):
    return min(FIXED, key=lambda name: median(plans[name][i] for i in fit))


def counts(choices):
    tally = Counter(choices)
    return "/".join(str(tally[name]) for name in FIXED)


def report(times, selected, family, name, folds):
    baseline = same_plan = replay = Decimal(0)
    cases = [c for c in times if family == "all" or c.startswith(family + "_")]
    choices = []
    wins = 0
    for case in cases:
        plans = times[case]
        reference, fixed, proposed = [], [], []
        for fit, test in folds:
            choice = best(plans, fit)
            choices.append(choice)
            reference.extend(plans["b4"][i] for i in test)
            fixed.extend(plans[selected[case]][i] for i in test)
            proposed.extend(plans[choice][i] for i in test)
        old, new = median(reference), median(proposed)
        baseline += old
        same_plan += median(fixed)
        replay += new
        wins += new < old
    delta = baseline - replay
    current = counts(selected[c] for c in cases)
    print(f"{family:10} {name:10} {baseline:12.7f} {same_plan:12.7f} {replay:12.7f} {delta:11.7f}"
          f" {100*delta/baseline:9.5f}% {current:9} {counts(choices):9} {wins}/{len(cases)}")


if __name__ == "__main__":
    times, selected = load(Path(sys.argv[1]))
    print("Plan counts = global/8/32. Pooled picks count two folds per input.")
    print("same_ms = fixed timing for the plan chosen by b4. Savings relative to measured b4.")
    print("family     fit>test          b4_ms      same_ms    replay_ms    saved_ms     saved  b4_plan   picks     wins")
    for family in ("all", "plain", "rowscaled", "sparsehard"):
        report(times, selected, family, "hindsight", [(REPS, REPS)])
        report(times, selected, family, "even>odd", [(EVEN, ODD)])
        report(times, selected, family, "odd>even", [(ODD, EVEN)])
        report(times, selected, family, "pooled", [(EVEN, ODD), (ODD, EVEN)])
