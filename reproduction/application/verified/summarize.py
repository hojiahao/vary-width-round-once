import csv
from pathlib import Path
import statistics
import sys

out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow(['case','pairs','cpu_solve_median_ms','gpu_solve_median_ms','median_paired_speedup','cpu_cert_median_ms','gpu_cert_median_ms','gpu_faster_pairs','cold_cpu_solve_ms','cold_gpu_solve_ms','max_solution_differences'])
for arg in sys.argv[1:]:
    p=Path(arg)
    with p.open() as f:r=list(csv.DictReader(f))
    groups={how:{int(x['rep']):x for x in r if x['backend']==how} for how in ('cpu','gpu')}
    cpu,gpu=groups['cpu'],groups['gpu']
    idx=sorted(j for j in cpu if j>=0)
    assert idx and sorted(gpu)==sorted(cpu)
    assert all(x['public_return_code']=='0' and x['certificate_calls']=='1' for x in r)
    median=lambda side,col:statistics.median(float(side[j][col]) for j in idx)
    ratio=[float(cpu[j]['solve_ms'])/float(gpu[j]['solve_ms']) for j in idx]
    out.writerow([r[0]['case'],len(idx),median(cpu,'solve_ms'),median(gpu,'solve_ms'),round(statistics.median(ratio),5),
                  median(cpu,'certificate_ms'),median(gpu,'certificate_ms'),sum(v>1 for v in ratio),
                  cpu[-1]['solve_ms'],gpu[-1]['solve_ms'],max(int(x['solution_endpoint_differences']) for x in r)])
