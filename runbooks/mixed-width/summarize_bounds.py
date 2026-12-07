"""Aggregate all planned rectangles. Separate saved modular channels from fallback conversions."""
from collections import defaultdict
from pathlib import Path
from statistics import median
import argparse
import csv
from itertools import groupby

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('result',type=Path,help='experiment directory containing raw/ planner outputs')
result=parser.parse_args().result
raw=result/'raw'
def write_report(rows,path):
    with path.open('w') as dst:
        out=csv.DictWriter(dst,fieldnames=rows[0]);out.writeheader();out.writerows(rows)
def family(key):
    if key.startswith('PPE'): return key
    if key.startswith('potrf'): return 'Pantheon-Cholesky'
    if key.startswith('gesv'): return 'Pantheon-inverse'
    if key.startswith('fold'): return 'diabetes-GP'
    return key
def padded(n,unit): return (n+unit-1)//unit*unit
cases=[]
for fp in sorted(raw.glob('*-blocks.csv')):
    with fp.open() as f:
        rects=[{k:int(v) for k,v in row.items() if k!='call'} for row in csv.DictReader(f)]
    key=fp.name.removesuffix('-blocks.csv')
    timings=defaultdict(list)
    with (raw/f'{key}-times.csv').open() as f:
        for row in csv.DictReader(f):
            times={k:float(row[k]) for k in ['profile_ms','classic_plan_ms','extra_scan_ms','segmented_plan_ms']}
            times['extra_scan_plus_plan_ms']=times['extra_scan_ms']+times['segmented_plan_ms']
            timings[(int(row['bin']),int(row['segments']))].append(times)
    one={(r['bin'],r['row_bin'],r['col_bin']):r for r in rects if r['segments']==1}
    for (bin_,segments),it in groupby(rects,key=lambda r:(r['bin'],r['segments'])):
        out=dict(family=family(key),call=key,bin=bin_,segments=segments)
        stats=dict.fromkeys(('rectangles','outputs','baseline_wide_rect','baseline_wide_outputs','new_wide_rect','new_wide_outputs',
                        'wide_to_modular_rect','wide_to_modular_outputs','wide_to_modular_added_macs','modular_blocks_saved_ge1',
                        'modular_blocks_saved_ge2','modular_blocks_saved_ge1_vs_one_segment','wide_to_modular_outputs_vs_one_segment',
                        'sum_channels_saved_by_rect','old_modular_mac','modular_mac_saved','padded_modular_mac_saved','old_padded_modular_mac'),0)
        for r in it:
            old,new=r['baseline_q'],r['segmented_q']
            single=one[(bin_,r['row_bin'],r['col_bin'])]['segmented_q']
            m,n,k=r['rows'],r['cols'],r['k']
            entries=m*n
            kp=padded(k,32); mp=padded(m,16); np=padded(n,16)
            stats['rectangles']+=1;stats['outputs']+=entries
            stats['baseline_wide_rect']+=old<0;stats['new_wide_rect']+=new<0
            stats['baseline_wide_outputs']+=entries*(old<0);stats['new_wide_outputs']+=entries*(new<0)
            if old<0<=new:
                stats['wide_to_modular_rect']+=1;stats['wide_to_modular_outputs']+=entries
                stats['wide_to_modular_added_macs']+=entries*k*new
            if single<0<=new:stats['wide_to_modular_outputs_vs_one_segment']+=entries
            if 0<=new<single:stats['modular_blocks_saved_ge1_vs_one_segment']+=1
            if old>=0:
                assert new>=0
                d=old-new
                assert d>=0
                stats['modular_blocks_saved_ge1']+=d>=1;stats['modular_blocks_saved_ge2']+=d>=2
                stats['sum_channels_saved_by_rect']+=d
                stats['old_modular_mac']+=entries*k*old;stats['modular_mac_saved']+=entries*k*d
                stats['padded_modular_mac_saved']+=mp*np*kp*d;stats['old_padded_modular_mac']+=mp*np*kp*old
        out.update(stats)
        times=timings[(bin_,segments)]
        assert len(times)==3
        for name in times[0]: out[name]=median(t[name] for t in times)
        cases.append(out)
write_report(cases,result/'case-summary.csv')
# S is clipped to k. The aggregation labels each configuration by REQUESTED S.
groups=defaultdict(list)
for key,rows in groupby(cases,key=lambda x:x['call']):
    by_settings={(x['bin'],x['segments']):x for x in rows}
    for s in (1,4,16,64):
        seg=min(s,max(z for b,z in by_settings))
        for bin_ in (0,8,32):
            x=by_settings[(bin_,seg)]
            groups[x['family'],bin_,s].append(x)
summary=[]
for (family_,bin_,s),group in sorted(groups.items()):
    total=dict(family=family_,bin=bin_,requested_segments=s,calls=len(group))
    for k in cases[0]:
        if k not in ('family','call','bin','segments'):
            total[k]=sum(r[k] for r in group)
    summary.append(total)
write_report(summary,result/'family-summary.csv')
print(f"{len(list(raw.glob('*-blocks.csv')))} captures, {sum(1 for f in raw.glob('*-checks.csv') for _ in list(csv.DictReader(f.open())))} exact reference checks")
for x in summary:
    if x['bin']==32 and x['requested_segments']==16:
        print(x['family'], x['calls'], 'blocks',x['modular_blocks_saved_ge1'],x['modular_blocks_saved_ge2'], '/',x['rectangles'], 'wide2crt',x['wide_to_modular_outputs'],'oldmodsaved%',round(100*x['modular_mac_saved']/max(1,x['old_modular_mac']),3),'extra_ms',round(x['extra_scan_plus_plan_ms'],3))
