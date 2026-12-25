"""Paired 212-product planner regression, with the original A100 fit frozen."""
import argparse
import csv
import ctypes as C
import json
import math
import os
from pathlib import Path
import random
from statistics import median
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[2]
MATCHED = ROOT / "runbooks/matched"
sys.path.insert(0, str(MATCHED))
from hybrid_peers.audit import check_suite, read
from paired import POLICY, SEED, load, measure
from run_matched import ROUNDS, digest, prepare_one, write_csv
from selector_trial import upload

BASE_ARCHIVE = "043595ec150dfdf02446720bc1ee61dd3c7ff6166cf8bf939aef0c9d2da0664d"
OLD = "d7c77efc2e9f57af59e303a08cefa449c164890c72369dce7927788bd6d47e64"
FIT = "116bfe5e3f2f4c3edd31548207cd940a31a3994d07acc7f6c72666b78c571c73"
MODEL = ROOT / "a100-model.txt"
HEADER = ROOT / "runbooks/selector-transfer/planner_dp.hpp"
BUILD = ROOT / "build"
PEERS = BUILD / "sc27-a100/peers"
TRIAL = ROOT / "results/recheck"
ARMS = ("uniform", "group32", "original", "repaired")


def prepare():
    # Reuse the first run's input generators and data. Only the planner
    # include path differs between the two adaptive builds.
    archive = ROOT.parent / "sc27-a100.tar.gz"
    if digest(archive) != BASE_ARCHIVE or digest(MODEL) != FIT or digest(HEADER) == OLD:
        raise ValueError("expected the original A100 bundle, frozen model and repaired planner")
    with tarfile.open(archive) as bundle:
        files = [f for f in bundle if f.isfile() and f.name.startswith(
            ("sc27-a100/peers/manifest.csv", "sc27-a100/peers/combo/",
             "sc27-a100/peers/hybrid_peers/", "sc27-a100/peers/science/", "sc27-a100/peers/raw/"))]
        bundle.extractall(BUILD, members=files, filter="data")
    check_suite(read(PEERS / "manifest.csv"))
    if digest(PEERS / "combo/planner_dp.hpp") != OLD:
        raise ValueError("unexpected baseline planner")
    # Keep the legacy include directory free of unrelated CUDA headers.
    legacy = BUILD / "original"
    legacy.mkdir(exist_ok=True)
    (legacy / "planner_dp.hpp").write_bytes((PEERS / "combo/planner_dp.hpp").read_bytes())
    print("Verified original planner, frozen model and 212 input digests")


def schedule(cases):
    check_suite(cases)
    rng = random.Random(SEED)
    ordered = sorted(cases, key=lambda case: case["case"])
    rng.shuffle(ordered)
    for case in ordered:
        orders = [list(ARMS) for _ in range(ROUNDS)]
        for order in orders:
            rng.shuffle(order)
        yield case, orders


def run():
    os.environ["OZAKI_TIME_MODEL"] = str(MODEL)
    cases = read(PEERS / "manifest.csv")
    original, repaired = [load(BUILD / (name + ".so")) for name in ARMS[2:]]
    if original.kernel == repaired.kernel:
        raise RuntimeError("planner libraries share CUDA symbols")
    for lib in (original, repaired):
        lib.product_policy.argtypes = [C.c_int]
        lib.product_policy.restype = C.c_int
        if (lib.config["barrett"], lib.config["channels"]) != (1, 4):
            raise ValueError("unexpected packing build")
    joint = repaired.product_policy(0)
    if original.product_policy(0) != joint or joint in POLICY:
        raise ValueError("incompatible planner enumerations")
    POLICY[joint] = "joint"
    methods = dict(uniform=(repaired, 0), group32=(repaired, 7),
                   original=(original, joint), repaired=(repaired, joint))
    TRIAL.mkdir()
    info = dict(cases=cases, seed=SEED, rounds=ROUNDS, model=digest(MODEL),
                legacy=digest(BUILD / "original/planner_dp.hpp"), repaired=digest(HEADER),
                builds=[original.config, repaired.config], archive=BASE_ARCHIVE)
    (TRIAL / "protocol.json").write_text(json.dumps(info, indent=2))
    partial = TRIAL / "rounds.partial"
    with partial.open("x", newline="") as stream:
        fields = ("case", "rep", "position", "method", "checked", "full_checked",
                  "ms", "selected", "mismatches", "full_mismatches", "batches", "channels", "fallbacks")
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for i, (case, orders) in enumerate(schedule(cases), 1):
            path = prepare_one(case, PEERS / "inputs", None)
            data = upload(case, path, repaired)
            try:
                reference = measure(repaired, data, -1)
                if reference["mismatches"] or reference["full_mismatches"]:
                    raise ArithmeticError(f"uniform reference failed: {path}")
                for rep, order in enumerate(orders):
                    for pos, name in enumerate(order):
                        lib, method = methods[name]
                        row = measure(lib, data, method)
                        writer.writerow(dict(case=case["case"], rep=rep, position=pos, method=name,
                                             checked=case["references"],
                                             full_checked=int(case["m"]) * int(case["n"]), **row))
                        if row["mismatches"] or row["full_mismatches"]:
                            raise ArithmeticError(f"{name} failed at {path} round {rep}")
                stream.flush()
                print(i, case["case"], flush=True)
            finally:
                original.matched_close(None)
                repaired.matched_close(data)
    partial.rename(TRIAL / "rounds.csv")
    write_csv(TRIAL / "summary.csv", list(summarize()))


def summarize():
    info = json.loads((TRIAL / "protocol.json").read_text())
    if (info["seed"] != SEED or info["rounds"] != ROUNDS or info["archive"] != BASE_ARCHIVE
            or info["model"] != FIT or digest(MODEL) != FIT or info["legacy"] != OLD
            or info["repaired"] != digest(HEADER) or info["repaired"] == OLD
            or len({b["sha256"] for b in info["builds"]}) != 2):
        raise ValueError("planner comparison provenance mismatch")
    records = iter(read(TRIAL / "rounds.csv"))
    for case, orders in schedule(info["cases"]):
        times = {arm: [] for arm in ARMS}
        choices = {"uniform": "global", "group32": "group32"}
        for rep, order in enumerate(orders):
            for pos, name in enumerate(order):
                row = next(records, None)
                if (not row or row["case"] != case["case"] or row["method"] != name
                        or int(row["rep"]) != rep or int(row["position"]) != pos
                        or row["checked"] != case["references"]
                        or int(row["full_checked"]) != int(case["m"]) * int(case["n"])
                        or int(row["mismatches"]) or int(row["full_mismatches"])
                        or row["selected"] not in ("global", "group8", "group32", "joint")
                        or choices.setdefault(name, row["selected"]) != row["selected"]
                        or not 0 < float(row["ms"]) < math.inf):
                    raise ValueError(f"bad call {case['case']} {rep} {name}")
                times[name].append(float(row["ms"]))
        yield dict(case=case["case"], old_plan=choices["original"], new_plan=choices["repaired"],
                   **{arm: median(values) for arm, values in times.items()})
    if next(records, None) is not None:
        raise ValueError("extra timing records")


def audit():
    rows = list(summarize())
    if read(TRIAL / "summary.csv") != [{k: str(v) for k, v in row.items()} for row in rows]:
        raise ValueError("per-input medians differ")
    print("Sum of input medians (ms)", *ARMS)
    for label, subset in [("all", rows), ("excluding Fiji 100", [r for r in rows if r["case"] != "fiji_100"]),
                          ("excluding Fiji", [r for r in rows if not r["case"].startswith("fiji_")])]:
        print(label, len(subset), *(round(math.fsum(r[a] for r in subset), 6) for a in ARMS))
    for other in ARMS[:-1]:
        ratios = [r[other] / r["repaired"] for r in rows]
        print("Repaired vs", other, "wins", sum(v > 1 for v in ratios),
              "of", len(rows), "median speedup", round(median(ratios), 6))
    for row in rows:
        if row["case"].startswith("fiji_"):
            print(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = {"prepare": prepare, "run": run, "audit": audit}
    parser.add_argument("action", choices=actions)
    actions[parser.parse_args().action]()
