"""Tabulate descriptive, preselected slices of the saved blind predictions. No model updates."""
import csv,hashlib,json
from pathlib import Path
import numpy as np
x=Path(__file__).resolve().parents[1]
m=x/'metrics'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def obj(p):return json.loads(p.read_text())
logs=obj(m/'trajectory_metrics.json')
cap=obj(m/'step_count_diagnostic/summary.json')['records']
sources=[m/'trajectory_metrics.json',m/'step_count_diagnostic/summary.json',m/'time_traces.csv']
c={}
with (m/'time_traces.csv').open(encoding='utf-8-sig')as f:
 for v in csv.DictReader(f):
  c[v['path'],int(v['MW']),int(float(v['t_s']))]=v
def vals(z):
 return np.asarray(z).round(10).tolist()
rows=[]
for r in logs['results']:
 p=r['path']; w=r['MW']; run=m/f'free_{p}_{w}.json'
 sources.append(run)
 z=obj(run)['runs']
 cp=next(i for i in cap if i['path']==p and i['mw']==w)
 assert cp['same_prefix']and cp['all_prior_dt_matched']and cp['updated_end_s']==80
 assert all(i['finite']and i['code']==0 for u in z for i in u['steps'])
 assert all(all(i['accepted']==len(i['dt'])for i in u['steps'])for u in z)
 if not r['completed']:
  failure=z[0]['reason']
  assert failure['finite'] and failure['code']==0 and failure['accepted']==16 and failure['t']<failure['target']
  rows.append(['incomplete',w,p,failure['t'],failure['target'],cp['peak_steps'],cp['score']])
  continue
 assert len(z)==3 and np.isclose(np.median([u['seconds']for u in z]),r['runtime_median_seconds'],atol=1e-9)
 assert abs(cp['score']-r['solver_score'])<1e-11
 path=m/f'profiles_{p}_{w}.npz';sources.append(path);a=np.load(path)
 pred=a['prediction']/[1.,1.,1.e19];ref=a['reference']/[1.,1.,1.e19]
 rho=a['rho'];wt=a['weight'];t=a['t_s']
 assert np.allclose(t,np.arange(0,81,2)) and np.allclose(wt.sum(axis=1),1)
 assert np.array_equal(wt[1]>0,((rho>=.25)&(rho<.90)))
 assert np.allclose(pred[0],ref[0])
 v=pred-ref
 curves=(wt[:,:,None]*v**2).sum(axis=1)**.5;bias=(wt[:,:,None]*v).sum(axis=1)
 e=(np.mean(curves[1:]**2,axis=0))**.5
 fields=['Ti_keV','Te_keV','ne19']
 assert np.allclose([r['rmse_'+s]for s in fields],e,rtol=1e-10,atol=1e-10)
 for i in range(1,len(t)):
  assert np.allclose(curves[i],[float(c[p,w,int(t[i])]['rmse_'+s])for s in fields],rtol=1e-10,atol=1e-10)
  assert np.allclose(bias[i],[float(c[p,w,int(t[i])]['bias_'+s])for s in fields],rtol=1e-10,atol=1e-10)
 for ti in [2,20,40,80]:
  i=ti//2
  rows.append(['error',w,p,ti,vals(curves[i]),vals(bias[i])])
  for r0 in [0.30,0.74]:
   ir=np.flatnonzero(np.isclose(rho,r0)).item()
   rows.append(['profile',w,p,ti,r0,vals(ref[i,ir]),vals(pred[i,ir])])
 rows.append(['halves',w,p,vals(np.sqrt((curves[1:21]**2).mean(axis=0))),vals(np.sqrt((curves[21:]**2).mean(axis=0))),vals(bias[1:21].mean(axis=0)),vals(bias[21:].mean(axis=0))])
output=dict(code=sha(Path(__file__)),sources={str(y.relative_to(x.parent)):sha(y)for y in sources},summary=rows,scope='Post hoc at fixed radii 0.30 and 0.74. Temperature in keV, density in 1e19 m^-3. No interpolation.')
target=m/'article_profiles.json'
data=json.dumps(output,indent=2,ensure_ascii=False,allow_nan=False)+'\n'
if not target.exists():
 with target.open('x')as f:f.write(data)
assert target.read_text()==data
print('PROFILES_VALIDATED',len(rows),len(sources),sha(target))
