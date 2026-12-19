import argparse, json, time, statistics
from pathlib import Path
import requests
p=argparse.ArgumentParser(); p.add_argument('url'); p.add_argument('image',type=Path); p.add_argument('--runs',type=int,default=5); a=p.parse_args()
if a.runs<2: p.error('Use at least two runs')
url=a.url.rstrip('/'); rows=[]
for i in range(a.runs):
    start=time.perf_counter(); row={'run':i+1}
    try:
        with a.image.open('rb') as f: r=requests.post(url+'/api/predict',files={'file':(a.image.name,f)},timeout=180)
        r.raise_for_status(); d=r.json(); row.update(label=d['label'],confidence=d['confidence'],server_seconds=d.get('analysis_seconds'),success=bool(d['label']))
    except Exception as e: row.update(success=False,error=str(e))
    row['seconds']=round(time.perf_counter()-start,3); rows.append(row); print(row,flush=True)
warm=[r['seconds'] for r in rows[1:] if r['success']]; report={'url':url,'success_rate':sum(r['success'] for r in rows)/len(rows),'warm_mean_seconds':statistics.mean(warm) if warm else None,'runs':rows}
Path('benchmark-report.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2)); raise SystemExit(0 if all(r['success'] for r in rows) else 1)
