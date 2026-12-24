"""Compare only actual common solver times of two accepted histories through t=72 s. No interpolation, fitting, data replacement, or model selection."""
from pathlib import Path
import hashlib,os,sys,subprocess,json,csv,pickle
import numpy as np
D=Path(os.environ['D'])
B=D.parent/'qlk_gridcheck17'
assert D.name=='qlk_reference' and not sys.flags.optimize
a=D/'results/full17';b=B/'results/full17'
def obj(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(B/'evidence/immutable_prefix.json')=='0680b74d469c0cea40cdb6c655d173d7ceb7d7feb705e0d7845e923623358d2f'
assert (b/'check_72.json').is_file()
records=obj(B/'evidence/time_grid_study.json')
assert sha(a/'check_72.json')==records['old_checks'] and sha(a/'resume.pkl')==records['old_resume']
assert sha(a/'check_66.json')==sha(b/'check_66.json')and sha(a/'interval_66.pkl')==sha(b/'interval_66.pkl')
assert sha(a/'cfg.json')==sha(b/'cfg.json')
sys.path.insert(0,str(D.parent/'qlk_experiments/src'))
from export_checked import read
import train_joint as j
with np.load(D/'deliverables/20MW/reference_2s.npz')as y:
    rho=y['rho'];vol=y['volume_m3'][0]
    assert np.allclose(y['volume_m3'],vol[None,:],rtol=1.e-12)
def steps(r):
    res={}
    for f in sorted(r.glob('check_*.json'),key=lambda v:float(v.stem[6:])):
        if not 66<=float(f.stem[6:])<=72:continue
        z=obj(f);assert z['passed'] and max(z['maxdiff'])<.01
        states=read(r/f'interval_{f.stem[6:]}.pkl')
        for st,post,prev,log in states['half']:
            if not 66.<=log['t']<=72.:continue
            assert log['t']==float(st.t) and log['branch']=='half' and log['trial']==z['trial']
            t=round(float(st.t),10)
            assert abs(t-float(st.t))<5.1e-11 and t not in res
            res[t]=(float(st.t),np.asarray(j.get_profiles(st)),float(log['h']),log['trial'])
    assert {66.,68.,70.,72.}<=set(res)
    return res
u,v=steps(a),steps(b)
assert np.array_equal(u[66.][1],v[66.][1])
matched=sorted(set(u)&set(v))
joined=[]
for t in matched:
    t0,y0,h0,f0=u[t]
    t1,y1,h1,f1=v[t]
    assert abs(t0-t1)<1.e-10 and np.isfinite(y0).all() and np.isfinite(y1).all()
    for tag,mask in [('full',rho>0),('scoring',(rho>=.25)&(rho<.90))]:
        w=vol[:,None]*mask[:,None]
        err=np.sqrt(np.sum(w*(y1-y0)**2,axis=0)/np.sum(w*y1**2,axis=0))*100
        row=dict(t=t,old_t=t0,new_t=t1,old_h=h0,new_h=h1,old_trial=f0,new_trial=f1,region=tag,Ti_pct=float(err[0]),Te_pct=float(err[1]),ne_pct=float(err[2]))
        joined.append(row)
        if t in (66,68,70,72):print('COMMON_OLD_NEW',tag,t,*np.round(err,6),flush=True)
p=B/'evidence/exact_time_repetition';p.mkdir(exist_ok=True)
with (p/'matched.csv').open('w',newline='')as fh:
    x=csv.DictWriter(fh,fieldnames=list(joined[0]));x.writeheader();x.writerows(joined)
info=dict(program=sha(Path(__file__)),shared_times=len(matched),rows=sha(p/'matched.csv'),original=sha(a/'check_72.json'),
 revised=sha(b/'check_72.json'),scope='Differences between two independently adapted fine histories after a common 66 s checkpoint. May include grid, path and integration sensitivity. Not a nested third-grid study, and not a bound on absolute error.')
for key in ('full','scoring'):
    info[key]={n:max((x[n],x['t'])for x in joined if x['region']==key)for n in ('Ti_pct','Te_pct','ne_pct')}
(p/'summary.json').write_text(json.dumps(info,sort_keys=True,indent=2,allow_nan=False)+'\n')
(p/'SHA256SUMS').write_text(''.join(sha(p/z)+'  '+z+'\n' for z in ['matched.csv','summary.json']))
print('COMMON_TIMES',len(matched),sha(p/'summary.json'))
