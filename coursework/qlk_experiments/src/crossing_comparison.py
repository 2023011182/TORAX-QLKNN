"""Recalculate crossing errors on common lines of the three main trajectories, with no model fitting."""
from pathlib import Path
import json,hashlib,csv,numpy as np
x=Path(__file__).resolve().parents[1]
metrics=x/'metrics'
p=metrics/'threshold_lines.csv'
models=['official','point','point_multi']
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
with p.open(encoding='utf-8-sig')as f: a=list(csv.DictReader(f))
results=[]
for ch in ('qi_itg','qe_tem','qe_etg'):
 b={m:{(z['axis'],z['grid']):z for z in a if z['channel']==ch and z['path']==m}for m in models}
 base=b[models[0]]
 assert all(set(d)==set(base)for d in b.values())
 joint=[k for k in base if all(d[k]['abs_error'] and np.isfinite(float(d[k]['abs_error']))for d in b.values())]
 assert all(len({d[k]['reference']for d in b.values()})==1 for k in base)
 vals=[]
 for m in models:
  d=b[m]
  diff=np.array([float(d[k]['prediction'])-float(d[k]['reference'])for k in joint])
  assert np.allclose(abs(diff),[float(d[k]['abs_error'])for k in joint],atol=1e-10)
  vals.append(float(np.mean(abs(diff))))
 results.append([ch,len(base),len(joint),*vals])
 print('PAIRED_CROSSING',ch,len(joint),*vals)
result=dict(paths=models,source=sha(p),script=sha(Path(__file__)),summary=results,scope='Post-test diagnostic restricted to common predicted and reference crossings on main paths.')
dst=metrics/'crossings_three_main.json'
s=json.dumps(result,indent=2,allow_nan=False)+'\n'
if not dst.exists():
 with dst.open('x')as f:f.write(s)
assert dst.read_text()==s
print('DIAGNOSTIC_SAVED',sha(dst))
