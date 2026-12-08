"""Fit four nonnegative stage-time regressions from the synthetic measurements."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np
from scipy.optimize import nnls


def features(stage, m, n, k, q, garner):
    pm, pn, pk = (m + 15) // 16 * 16, (n + 15) // 16 * 16, (k + 31) // 32 * 32
    if stage == "pack":
        return [1, pm * pk * q / 1e6]
    if stage == "gemm":
        traffic = q * ((pm + pn) * pk + 4 * pm * pn)
        return [1, pm * pn * pk * q / 1e9, traffic / 1e6]
    if stage == "recover":
        return [1, m * n * garner / 1e6, m * n / 1e6]
    if stage == "wide":
        return [1, m * n * k / 1e9, k / 1e3]
    raise ValueError(stage)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory", type=Path)
    directory = ap.parse_args().directory
    by_shape = defaultdict(list)
    with (directory / "stages.csv").open() as stream:
        for row in csv.DictReader(stream):
            key = (row["stage"], *(int(row[x]) for x in ("m", "n", "k", "q", "garner")))
            by_shape[key].append(float(row["ms"]))
    # Some shapes have the same single-operand packing dimensions.
    if sum(map(len, by_shape.values())) != 845:
        raise ValueError("calibration does not contain all 845 observations")
    models = []
    with (directory / "fit-check.csv").open("w") as stream:
        out = csv.writer(stream)
        out.writerow(["stage","m","n","k","q","garner","measured_ms","predicted_ms"])
        for stage in ("pack", "gemm", "recover", "wide"):
            keys = [key for key in by_shape if key[0] == stage]
            x = np.array([features(*key) for key in keys], dtype=float)
            y = np.array([median(by_shape[key]) for key in keys])
            if not np.all(np.isfinite(y) & (y > 0)):
                raise ValueError("invalid measured stage time")
            coef, _ = nnls(x / y[:, None], np.ones(len(y)))
            models.extend(coef)
            for key, observed, predicted in zip(keys, y, x @ coef):
                out.writerow([*key, observed, predicted])
    (directory / "model.txt").write_text("OZAKI_STAGE_MS_V1\n" +
                                        " ".join(f"{v:.17g}" for v in models) + "\n")


if __name__ == "__main__":
    main()
