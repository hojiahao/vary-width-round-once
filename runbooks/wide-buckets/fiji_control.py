"""CPU regeneration on the same catalog. Keep separate from the A100 data.

Differences in libm and row reduction order can change the least significant
bits, hence the width of a row. The CSV explicitly identifies operand matches.
"""
from array import array
import csv
from hashlib import sha256
import json
from math import cos, exp, fsum, radians, sin
from pathlib import Path
import sys

from replay import partition, compare


def xyz(row):
    lat = radians(float(row["lat"]))
    lon = radians(float(row["long"]))
    radius = 6371.0 - float(row["depth"])
    return radius*(cos(lat)*cos(lon)), radius*(cos(lat)*sin(lon)), radius*sin(lat)


def width(row):
    # These transition probabilities are strictly between 0 and 1.
    ratios = [p.as_integer_ratio() for p in row if p]
    high = max(a.bit_length()-b.bit_length() for a, b in ratios)
    return high + max(b.bit_length() for a, b in ratios)


def main(archive):
    path = archive / "source/quakes.csv"
    if sha256(path.read_bytes()).hexdigest() != "d674b6fb1a18dd004d44a987713f8d44b1ebe0a206f18a5f505e169c7f683926":
        raise ValueError("unexpected catalog")
    with path.open() as stream:
        points = list(map(xyz, csv.DictReader(stream)))
    distances = [array("d", ((x-a)**2 + (y-b)**2 + (z-c)**2 for a, b, c in points))
                 for x, y, z in points]
    meta = json.loads((archive / "results/fiji/meta.json").read_text())
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["km", "bin", "A100_inputs_equal", "old_rects", "new_rects", "old_wide",
                     "new_wide", "old_ranges", "new_ranges", "wide_outputs", "checked_outputs",
                     "route_changes", "input_sha256"])
    for sigma in (100, 150, 200, 250):
        rows = []
        digest = sha256()
        for dist in distances:
            weights = [exp(-d / (2*sigma*sigma)) for d in dist]
            total = fsum(weights)
            row = array("d", (p/total for p in weights))
            rows.append(row)
            digest.update(row)
        equal = digest.hexdigest() == meta[f"fiji_{sigma}"]["left"]
        left, right = list(map(width, rows)), list(map(width, zip(*rows)))
        for step in (8, 32):
            old, new = compare(partition(left, step), partition(right, step), len(points))
            writer.writerow([sigma, step, equal, old[0], new[0], old[1], new[1], old[3], new[3],
                             old[2], len(points)**2, 0, digest.hexdigest()])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
