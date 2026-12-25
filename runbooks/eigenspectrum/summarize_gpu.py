"""Check the paired ELSES logs and recompute the table without CUDA or NumPy."""
import argparse
import csv
import hashlib
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median

METHODS = ('uniform', 'group32', 'auto-joint')
STAGES = ('solve_ms', 'sparse_ms', 'product1_ms', 'product2_ms', 'bound_ms')


def read_case(folder, case):
    env = json.loads((folder / (case+'-gpu-environment.json')).read_text())
    if hashlib.sha256((folder/'model.txt').read_bytes()).hexdigest() != env['hashes']['model.txt']:
        raise ValueError('timing model differs from the run')
    with (folder / (case+'-gpu-timings.csv')).open(newline='') as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 24:
        raise ValueError('expected one warmup and seven three-method rounds')
    totals = {method: [] for method in METHODS}
    for i in range(8):
        group = rows[3*i:3*i+3]
        if {row['method'] for row in group} != set(METHODS):
            raise ValueError('incomplete round')
        for j, row in enumerate(group):
            if (row['case'], int(row['round']), int(row['position'])) != (case, i, j):
                raise ValueError('invalid paired order')
            times = [float(row[stage]) for stage in STAGES]
            total = float(row['total_ms'])
            if not all(isfinite(t) and t > 0 for t in times) or not isclose(sum(times), total):
                raise ValueError('inconsistent timing')
            if not isclose(sum(times[1:]), float(row['verify_ms'])):
                raise ValueError('inconsistent verification time')
            if i:
                totals[row['method']].append(total)
    for key in ('vectors', 'product1', 'product2', 'certificate'):
        if len({row[key] for row in rows}) != 1 or len(rows[0][key]) != 64:
            raise ValueError(f'inconsistent {key}')
    return totals, rows[0]


def check_and_report(base, case):
    n = int(case.removeprefix('PPE'))
    facts = json.loads((base / (case+'-independent-audit.json')).read_text())
    reference = json.loads((base / (case+'-second-eigensolver.json')).read_text())
    operands = json.loads((base / (case+'-operands.json')).read_text())
    if (facts['exact_scalar_enclosure_checks'] != n or not facts['operand_digests_verified']
            or reference['inside'] != n or reference['count'] != n):
        raise ValueError('incomplete numerical check')
    certificate = None
    for variant in ('pilot', 'tuned'):
        totals, first = read_case(base / variant, case)
        if first['product1'] != operands['gproduct'] or first['product2'] != operands['rproduct']:
            raise ValueError('product digest differs from the host audit')
        if certificate is not None and certificate != first['certificate']:
            raise ValueError('numerical results differ between builds')
        certificate = first['certificate']
        print(case, variant, 'median ms', {m: round(median(v), 4) for m, v in totals.items()})
        for method in METHODS[:-1]:
            ratios = [t/j for t, j in zip(totals[method], totals['auto-joint'])]
            print(f'  {method}/auto-joint paired median {median(ratios):.5f}x, '
                  f'auto-joint faster in {sum(x > 1 for x in ratios)}/7')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('results', type=Path, nargs='?',
                        default=Path(__file__).resolve().parent / 'results/gpu-a100')
    args = parser.parse_args()
    for name in ('PPE354', 'PPE3594'):
        check_and_report(args.results, name)
