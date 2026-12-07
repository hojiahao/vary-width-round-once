"""Summarize paired solve+verify and verifier-only differences per input."""
import csv,random,statistics,sys
from pathlib import Path
d=Path(__file__).resolve().parent
result=[]
for case in sys.argv[1:]:
 data=list(csv.DictReader((d/(case+'-timings.csv')).open()))
 methods=list(dict.fromkeys(r['method'] for r in data))
 rounds=sorted({int(r['round']) for r in data if int(r['round'])})
 if (set(methods) not in ({'uniform','group8','group32','frozen'},{'uniform','group8','group32','auto-mixed'})
     or not rounds or rounds!=list(range(1,rounds[-1]+1))):
  raise ValueError(f'{case}: incomplete method or repetition set')
 if len({(r['method'],int(r['round'])) for r in data})!=len(data) or len(data)!=4*(len(rounds)+1):
  raise ValueError(f'{case}: incomplete or repeated observation')
 assert all(len({r[k] for r in data})==1 for k in ('lower_sha','upper_sha','product1_sha','product2_sha'))
 for method in methods:
  a={int(r['round']):r for r in data if r['method']=='uniform' and int(r['round'])}
  b={int(r['round']):r for r in data if r['method']==method and int(r['round'])}
  assert a.keys()==b.keys()==set(rounds)
  for key in ('total_ms','solve_ms','verify_ms','product1_ms','product2_ms'):
   x=[float(a[i][key]) for i in rounds]
   y=[float(b[i][key]) for i in rounds]
   dif=[p-q for p,q in zip(x,y)]
   pct=[100*(p-q)/p for p,q in zip(x,y)]
   rng=random.Random(912421)
   ci=sorted(statistics.median(rng.choices(dif,k=len(dif))) for _ in range(15000))
   q=statistics.quantiles(ci,n=40,method='inclusive')
   result.append(dict(case=case,method=method,endpoint=key,median_ms=statistics.median(y),median_paired_saved_ms=statistics.median(dif),ci95_low_ms=q[0],ci95_high_ms=q[-1],median_paired_saved_pct=statistics.median(pct),wins=sum(v>0 for v in dif),chosen1=b[1]['chosen1'],chosen2=b[1]['chosen2']))
with (d/'summary.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=result[0]);w.writeheader();w.writerows(result)
