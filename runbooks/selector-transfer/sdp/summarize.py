"""Seven-round paired effects and an unconstrained, retrospective per-call reference."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

FIXED = ('uniform','group8','group32')
POLICIES = (*FIXED,'auto-mixed','auto-timed')
FIELDS = ('total_ms','product_ms','primal_product_ms','dual_product_ms')


def summarize(path):
    with path.open() as f:
        by_key = {(int(r['round']),r['method']):r for r in csv.DictReader(f)}
    paired = {}
    stats = {}
    for name in POLICIES:
        rows = [by_key[i,name] for i in range(1,8)]
        stats[name] = {field:median(float(r[field]) for r in rows) for field in FIELDS}
        stats[name]['chosen_primal'] = sorted({r['chosen_primal'] for r in rows})
        stats[name]['chosen_dual'] = sorted({r['chosen_dual'] for r in rows})
    for ref in ('uniform','group32','auto-mixed'):
        paired[ref] = {}
        for field in ('total_ms','product_ms'):
            delta = [float(by_key[i,ref][field])-float(by_key[i,'auto-timed'][field]) for i in range(1,8)]
            paired[ref][field] = {'savings_median':median(delta),'min':min(delta),'max':max(delta),
                                  'faster_rounds':sum(x>0 for x in delta),'raw':delta}
    best = {f:min(FIXED,key=lambda m:stats[m][f]) for f in FIELDS[2:]}
    reference = sum(stats[m][f] for f,m in best.items())
    return dict(medians=stats,paired_savings=paired,retrospective_fastest=best,
                fixed_per_call_sum_ms=reference,
                per_call_excess_ms={m:sum(stats[m][f] for f in FIELDS[2:])-reference
                                    for m in POLICIES[-2:]})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    args=p.parse_args()
    result={d.name:summarize(d/'timings.csv') for d in sorted(args.directory.iterdir()) if d.is_dir()}
    print(json.dumps(result,indent=2))
