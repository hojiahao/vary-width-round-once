"""Rebuild the contrast against NearSum and validate timing/correctness coverage."""
import csv
import json
from pathlib import Path
from statistics import median

RUN = Path(__file__).resolve().parents[1] / "run"
OUT = Path(__file__).resolve().parent
METHODS = {"uniform", "group8", "group32", "auto-mixed", "nearsum"}
FILES = {"PPE354": RUN/"eigen/PPE354-timings.csv",
         "PPE3594": RUN/"eigen/PPE3594-timings.csv",
         "BCSSTK14": RUN/"bcsstk14/timings.csv"}

def read(file):
    with file.open(newline="") as f:
        return list(csv.DictReader(f))

def medians(rows, field):
    return {key:median(float(r[field]) for r in rows if r["method"]==key) for key in sorted(METHODS)}

def main():
    summary = {}
    rounds_out = []
    for case,path in FILES.items():
        rows = read(path)
        assert len(rows)==40, (case,len(rows))
        assert all(r['case']==case for r in rows)
        assert all(int(r[k])==0 for r in rows for k in r if k.endswith('_differences'))
        for rep in range(8):
            trial = [r for r in rows if int(r['round'])==rep]
            assert {r['method'] for r in trial}==METHODS
            assert {int(r['position']) for r in trial}==set(range(5))
            if rep == 0:
                assert trial[0]['method'] == 'uniform'
        n = {"PPE354":354, "PPE3594":3594, "BCSSTK14":1806}[case]
        product_names = ["product"] if case=="BCSSTK14" else ["product1","product2"]
        for field,expected in [(f,n*n) for f in product_names]+[("lower",n),("upper",n)]:
            assert all(int(row[field+"_compared"])==expected for row in rows)
            digest_column = field+("_sha256" if case=="BCSSTK14" else "_sha")
            assert len({row[digest_column] for row in rows})==1
        timed = [r for r in rows if int(r['round'])]
        saved = []
        pct = []
        for rep in range(1,8):
            trial = {r['method']:float(r['total_ms']) for r in timed if int(r['round'])==rep}
            delta = trial['nearsum']-trial['auto-mixed']
            saved.append(delta)
            pct.append(100*delta/trial['nearsum'])
            rounds_out.append({'case':case,'round':rep,'near_ms':trial['nearsum'],'auto_ms':trial['auto-mixed'],'saved_ms':delta})
        checks={k:int(rows[0][k]) for k in rows[0] if k.endswith('_compared')}
        summary[case]={'rounds':7,'methods':medians(timed,'total_ms'),'median_paired_saving_ms':median(saved),
                       'median_paired_saving_percent':median(pct),'auto_faster_rounds':sum(x>0 for x in saved),
                       'compared_per_observation':checks, 'total_differing_words':0}
    with (OUT/'seconds-saved-per-round.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['case','round','near_ms','auto_ms','saved_ms','saved_seconds'])
        writer.writeheader()
        writer.writerows({**r,'saved_seconds':r['saved_ms']/1000} for r in rounds_out)
    (OUT/'verified-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))
if __name__=='__main__':
    main()
