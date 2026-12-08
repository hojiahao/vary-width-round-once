"""Independently check an archived SDP certificate with exact rational arithmetic."""
import argparse
import csv
from fractions import Fraction
import json
from pathlib import Path
import numpy as np
from experiment import INPUTS, file_hash, load_problem


def exact_gram_lower(a):
    # One common power of two makes all entries in a and all sums exact integers.
    ratios = [[float(t).as_integer_ratio() for t in row] for row in a]
    scale = max(b for row in ratios for _,b in row)
    matrix = np.array([[n*(scale//d) for n,d in row] for row in ratios],dtype=object)
    return matrix @ matrix.T, scale**2


def verify(directory):
    case = directory.name
    problem = directory/(case+'.dat-s')
    if file_hash(problem) != INPUTS[case]:
        raise ValueError('wrong source')
    cost = load_problem(problem)
    n = len(cost)
    y = list(map(Fraction,np.load(directory/'dual-y.npy')))
    h2,hden = exact_gram_lower(np.load(directory/'primal-factor.npy'))
    l2,lden = exact_gram_lower(np.load(directory/'dual-factor.npy'))
    hcr = np.load(directory/'primal-exact.npy')
    lcr = np.load(directory/'dual-exact.npy')
    lower = Fraction(0)
    norm = Fraction(0)
    for i in range(n):
        if h2[i,i] > hden:
            raise AssertionError('primal PSD completion unavailable')
        row_norm = Fraction(0)
        for j in range(n):
            hij = Fraction(h2[i,j],hden)
            lij = Fraction(l2[i,j],lden)
            c = Fraction(cost[i,j])
            if float(hij) != hcr[i,j] or float(lij) != lcr[i,j]:
                raise AssertionError('stored correctly rounded Gram is wrong')
            lower += c*(1 if i==j else hij)
            residual = (y[i] if i==j else 0) - c - lij
            row_norm += abs(residual)
        norm = max(norm,row_norm)
    upper = sum(y)+n*norm
    rows = list(csv.DictReader((directory/'timings.csv').open()))
    if any(not (Fraction.from_float(float(r['lower'])) <= lower <= upper
                <= Fraction.from_float(float(r['upper']))) for r in rows):
        raise AssertionError('reported enclosure misses exact certificate')
    return {'case':case,'records':len(rows),'gram_entries_verified':2*n*n,
            'endpoints_contain_exact_certificate':True,
            'rational_feasible_objective':str(lower),'rational_upper_bound':str(upper)}


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    args=parser.parse_args()
    print(json.dumps(verify(args.directory),indent=2))
