"""Audit one-call truncation opportunities on two separate archived A100 runs.

    python3 -B one_shot.py JOINT_RESULTS MATCHED_RESULTS/gate OUTPUT

The first run includes isolated rectangle trials and forced-prefix checks.
The second run times complete products with its own calibration. Never add
times across these experiments. All replay estimates exclude the cost of
predicting a policy and cannot demonstrate a cold-call GPU speedup.
"""
import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

import product_gate as gate
from run_matched import MANIFEST_SHA, digest, read_manifest, write_csv
from summarize_joint import require, rows


PREFIXES = (18, 20, 22)


class Trial(NamedTuple):
    coord: tuple[int, int]
    cap: int
    ms: float
    repairs: int


def product_costs(root):
    # Validate independent gate calls including the actual choice made before
    # the test rounds. Require a saved summary so replay stays read-only.
    require((root / "summary.csv").is_file(), "missing complete-product summary")
    gate.replay(root)
    records = list(rows(root / "summary.csv"))

    def total(field):
        return math.fsum(float(r[field]) for r in records)

    joint = total(gate.JOINT)
    saved = joint - total(gate.GATE)
    acquisition = total("local_setup_wall_ms") + total("pilot_wall_ms")
    # A lower bound on the sum of the *recorded* medians for a selector
    # restricted to these two warmed arms. No oracle choices enter the policy.
    floor = math.fsum(min(float(r[gate.JOINT]), float(r[gate.LOCAL])) for r in records)
    return {
        "inputs": len(records),
        "joint_ms": joint,
        "locally_tuned_ms": total(gate.LOCAL),
        "frozen_gate_ms": total(gate.GATE),
        "joint_setup_wall_ms": total("joint_setup_wall_ms"),
        "local_setup_wall_ms": total("local_setup_wall_ms"),
        "local_setup_faster": sum(float(r["local_setup_wall_ms"]) < float(r["joint_setup_wall_ms"])
                                  for r in records),
        "two_arm_pilots_wall_ms": total("pilot_wall_ms"),
        "extra_setup_and_pilots_wall_ms": acquisition,
        "sweeps_to_recoup": math.floor(acquisition / saved) + 1 if saved > 0 else None,
        "optimistic_two_warmed_arm_floor_ms": floor,
        "maximum_savings_from_arm_selection_ms": joint - floor,
    }


def forced_repairs(path, cases):
    # These checks force q even where it would not shorten the exact prefix.
    observed = {}
    for row in rows(path):
        name = row["case"]
        if name not in cases or row["method"] != "truncated":
            continue
        key = (name, int(row["forced_q"]))
        count = int(row["outputs"])
        require(key not in observed and int(row["mismatches"]) == 0, key)
        require(count == cases[name][0] * cases[name][1] and int(row["independent_checks"]) == 512, key)
        require(0 <= int(row["repairs"]) <= count and int(row["truncated"]) > 0, key)
        observed[key] = int(row["repairs"])
    require(set(observed) == {(case, q) for case in cases for q in PREFIXES}, "forced checks")
    return {
        "outputs_per_prefix": sum(m * n for m, n, _ in cases.values()),
        "repairs": {q: sum(observed[case, q] for case in cases) for q in PREFIXES},
    }


def read_trials(path, cases):
    """Parse the ordered pilots emitted by gpu_repeated.cuh, checking the winners."""
    records = {}
    setup_ms = []
    completed = set()
    pending = {}
    block = {}
    report = None
    winner_repairs = truncated = 0
    for line in path.read_text().splitlines():
        if line.startswith(("pilot ", "tune ")):
            require(report is None, line)
            kind, *tokens = line.split()
            fields = dict(word.split("=") for word in tokens)
            coord = int(fields["row"]), int(fields["col"])
            if kind == "pilot":
                q, cap = int(fields["q"]), int(fields["cap"])
                ms, repairs = float(fields["median_ms"]), int(fields["repairs"])
                require(q not in pending and 0 < ms < math.inf and repairs >= 0, line)
                require(cap > 0 if pending else cap == 0 and repairs == 0, line)
                pending[q] = Trial(coord, cap, ms, repairs)
                continue
            require(pending and coord not in block, line)
            exact = next(iter(pending))
            require(list(pending) == [exact] + [q for q in PREFIXES if q < exact], line)
            require(all(t.coord == coord for t in pending.values()), line)
            winner = pending[int(fields["winner"])]
            require(winner.cap == int(fields["cap"]) and
                    winner.ms == min(t.ms for t in pending.values()), line)
            winner_repairs += winner.repairs
            truncated += int(winner.cap > 0)
            duration = float(fields["setup_ms"])
            require(0 < duration < math.inf, line)
            setup_ms.append(duration)
            block[coord] = pending
            pending = {}
        elif line.startswith("completed "):
            name = line.split()[1]
            require(name in cases and name not in completed and block and not pending, line)
            require(report == f"{name} truncated={truncated} repairs={winner_repairs}", line)
            for (i, j), trials in block.items():
                require(0 <= i < cases[name][0] and 0 <= j < cases[name][1], name)
                require(all(t.repairs <= cases[name][0] * cases[name][1] for t in trials.values()), name)
                records[name, i, j] = trials
            completed.add(name)
            winner_repairs = truncated = 0
            block.clear()
            report = None
        else:
            require(report is None and re.fullmatch(r"\S+ truncated=\d+ repairs=\d+", line), line)
            report = line
    require(completed == cases.keys() and not block and not pending and report is None, path)
    return records, math.fsum(setup_ms)


def fit(training):
    """Minimize the worst cost ratio across other shapes with the same exact q.

    Require a strict saving on every contributing shape and at least two
    distinct shapes. The exact prefix wins ties and covers unseen widths.
    """
    costs = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
    for shape, trials in training:
        exact = next(iter(trials))
        for q, trial in trials.items():
            costs[exact][shape][q] += trial.ms
    choices = {}
    for exact, shapes in costs.items():
        if len(shapes) < 2:
            continue
        best = 1.0
        for q in PREFIXES:
            if q < exact:
                worst = max(times[q] / times[exact] for times in shapes.values())
                if worst < best:
                    choices[exact] = q
                    best = worst
    return choices


def evaluate(trials, choices, path):
    details = []
    for key, selected in choices.items():
        exact = next(iter(trials[key]))
        chosen = trials[key][selected]
        details.append(dict(case=key[0], row=key[1], col=key[2], exact_q=exact, chosen_q=selected,
                            exact_ms=trials[key][exact].ms, chosen_ms=chosen.ms, repairs=chosen.repairs))
    write_csv(path, details)
    return {
        "eligible_rectangles": len(details),
        "shortened": sum(r["exact_q"] != r["chosen_q"] for r in details),
        "faster": sum(r["chosen_ms"] < r["exact_ms"] for r in details),
        "slower": sum(r["chosen_ms"] > r["exact_ms"] for r in details),
        "repairs": sum(r["repairs"] for r in details),
        "isolated_exact_median_sum_ms": math.fsum(r["exact_ms"] for r in details),
        "isolated_screened_median_sum_ms": math.fsum(r["chosen_ms"] for r in details),
    }


def screen(root, cases, output):
    require(digest(root / "planning.log") != digest(root / "repeated.log"), "duplicate replay")
    training, setup = read_trials(root / "planning.log", cases)
    rules = {}
    for held in sorted(set(cases.values())):
        rules[held] = fit((cases[key[0]], trials) for key, trials in training.items()
                          if cases[key[0]] != held)
    # Use only the planned exact channel count before revealing replay times.
    choices = {}
    for key, trials in training.items():
        exact = next(iter(trials))
        choices[key] = rules[cases[key[0]]].get(exact, exact)
    test, _ = read_trials(root / "repeated.log", cases)
    require(training.keys() == test.keys(), "different rectangle layouts")
    for key in training:
        require(list(training[key]) == list(test[key]), key)
        for q, trial in training[key].items():
            repeat = test[key][q]
            require((trial.cap, trial.repairs) == (repeat.cap, repeat.repairs), key)

    # Freeze the rule on all 51 inputs for the two larger squares. At inference
    # only the lossless channel count is visible, never repair counts or times.
    frozen = fit((cases[key[0]], trials) for key, trials in training.items())
    squares = {name: (8192, 8192, 8192) for name in ("plain8192", "rowscaled8192")}
    large, _ = read_trials(root / "large8192.log", squares)
    transferred = {}
    for name in squares:
        selected = {}
        for key, trials in large.items():
            if key[0] == name:
                exact = next(iter(trials))
                selected[key] = frozen.get(exact, exact)
        transferred[name] = evaluate(large, selected, output / f"{name}_replay.csv")
    return {
        "held_out_shapes": len(rules),
        "original_local_tuning_ms": setup,
        "leave_shape_out": evaluate(test, choices, output / "rectangle_replay.csv"),
        "frozen_channel_map_for_larger_squares": frozen,
        "transfer": transferred,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("joint", type=Path)
    parser.add_argument("gate", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    require(digest(args.joint / "inputs.csv") == MANIFEST_SHA, "input digest")
    cases = {r["case"]: tuple(int(r[k]) for k in ("m", "n", "k")) for r in read_manifest()}
    args.output.mkdir(parents=True, exist_ok=True)
    report = {
        "gate_model": digest(args.gate / "model.txt"),
        "joint_model": digest(args.joint / "calibration/model.txt"),
        "warmed_product_diagnostic": product_costs(args.gate),
        "forced_checks": forced_repairs(args.joint / "whole.csv", cases),
        "isolated_rectangle_replay": screen(args.joint, cases, args.output),
    }
    result = json.dumps(report, indent=2, allow_nan=False)
    (args.output / "summary.json").write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
