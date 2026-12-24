"""Check independent 17 MW three-grid data on the exact retained interval ending at 70.25 s."""
from pathlib import Path
from export_checked import D,sha,read
import json,subprocess,csv,os,sys
import numpy as np
assert sys.argv[1:]in (['--fixed'],['--export'])and not sys.flags.optimize
release='--export'in sys.argv
e=D/'results/independent_replay'
def verify(folder):
    subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=folder,check=True)
def load(f):return json.loads(f.read_text())
d=e/'fine_history_512'
verify(d)
s=d/'results/sensitivity_fine1701'
case=D/'results/full17'
import pilot
with np.load(s/'profiles_512.npz',allow_pickle=False)as z:
    uniform=z['profiles']; t=z['t']; vol=z['vol']; resid=np.max(np.abs(z['res']))
assert uniform.shape==(512,3,25) and np.array_equal(t,np.arange(1,513)/256.+69.)
assert np.isfinite(uniform).all() and uniform.min()>0 and np.all(vol>0) and resid<=1e-8
with np.load(e/'fine_history_384/results/sensitivity_fine1701/profiles_384.npz',allow_pickle=False)as z:
    assert np.array_equal(z['profiles'],uniform[:384])
blocks=sorted([load(f)for f in case.glob('check_*.json')if 69<float(f.stem[6:])<=70.25],key=lambda v:v['t'])
assert blocks[0]['t0']==69 and blocks[-1]['t']==70.25 and all(v['passed']for v in blocks)
assert all(x['t']==y['t0']for x,y in zip(blocks,blocks[1:]))
tr=[];pr=[]
for b in blocks:
    samples=read(case/('interval_%g.pkl'%b['t']))['half']
    assert len(samples)==b['half'] and float(samples[-1][0].t)==b['t']
    for z in samples:
        assert np.allclose(vol,np.diff(z[0].geometry.volume_face),rtol=1e-13,atol=1e-12)
        tr.append(float(z[0].t))
        pr.append(np.array(pilot.profiles(z[0])))
tr=np.array(tr);pr=np.stack(pr)
assert np.all(np.diff(tr)>0) and tr[-1]==70.25 and np.array_equal(tr,t[1:320:2])
def pct(x,y):
    w=100*np.sqrt(np.sum((x-y)**2*vol,axis=2)/np.sum(y**2*vol,axis=2))
    assert np.isfinite(w).all()
    return w
both,ir,iu=np.intersect1d(tr,t,assume_unique=True,return_indices=True)
assert both[-1]==70.25 and len(both)==160
fixed=pct(pr[ir],uniform[iu])
print('UNIFORM_GRID_MATCH',len(both),np.round(fixed.max(axis=0),6),np.round(fixed[-1],6),flush=True)
if not release:sys.exit(0)
assert np.array_equal(ir,np.arange(160)) and np.array_equal(iu,np.arange(1,320,2))
assert np.array_equal(t[:320:2],(np.r_[69.,tr[:-1]]+tr)/2)
dest=D/'deliverables/diagnostics/local_grid_17'
dest.mkdir(exist_ok=True,parents=True)
with (dest/'matched.csv').open('w',newline='')as fd:
    w=csv.writer(fd)
    w.writerow(['t_s','Ti_pct','Te_pct','ne_pct'])
    w.writerows(zip(tr,*fixed.T))
summary=dict(MW=17,start_s=69,end_s=70.25,matched_times=len(tr),extra_steps=320,max_pct=fixed.max(axis=0).tolist(),final_pct=fixed[-1].tolist(),
    max_res=float(resid),passed=bool(fixed.max()<1.),scope='The accepted fine trajectory and the independently evolved extra-fine trajectory from 69 s have identical matched times after strict bisection of all steps through 70.25 s. Segment after 70.25 s omitted because its original trajectory was superseded.',
    source=sha(Path(__file__)),evidence=[sha(d/'SHA256SUMS')],blocks={f'interval_{z["t"]:g}.pkl':sha(case/('interval_%g.pkl'%z['t']))for z in blocks})
(dest/'summary.json').write_text(json.dumps(summary,allow_nan=False,indent=2)+'\n')
(dest/'SHA256SUMS').write_text(''.join(sha(f)+'  '+f.name+'\n' for f in sorted(dest.iterdir())if f.is_file()and f.name!='SHA256SUMS'))
print('EXTRA_FINE_SEGMENT',len(tr),np.round(fixed.max(axis=0),6),np.round(fixed[-1],6),summary['passed'],flush=True)
assert summary['passed']
