"""Verify the repeated 69--71 s run from a fixed, identical saved history."""
import sys,json,numpy as np,os
from pathlib import Path
from export_checked import D,sha,read
from pilot import profiles
from worker import QLK
assert not sys.flags.optimize
n=int(sys.argv[1])
assert n in (128,256,384,512)
def load(f):return json.loads(f.read_text())
a=D/'results/independent_replay'
s=a/f'fine_history_{n}'
r=D/'results/full17'
old=load(a/'cloud_evidence_4/results/sensitivity_third1701/third_grid.json')
assert old['initial_state_sha']==sha(r/'interval_69.pkl') and max(old['max_pct'])>1.38
folder=s/'results/sensitivity_fine1701'
data=folder/f'profiles_{n}.npz'
if n==512:
    proof=load(folder/'independent_fine.json')
    assert proof['start_history']==sha(r/'interval_69.pkl')
    assert proof['method_sha256']==sha(s/'src/independent_renew17.py')
    assert sha(data)==proof['data_sha'] and proof['max_res']<=1.e-8 and proof['direct_sha']==sha(QLK)
with np.load(data,allow_pickle=False)as x:
    grid=x['t']; three=x['profiles']; weight=x['vol']; res=x['res']
assert grid.shape==(n,) and np.array_equal(grid,np.arange(1,n+1)/256.+69.)
assert np.all(three>0)and np.all(np.isfinite(three))and three.shape==(n,3,25)
assert np.max(np.abs(res))<=1.e-8 and np.isfinite(res).all()and np.min(weight)>0
original=read(r/'interval_69.pkl')['half'][-1]
assert np.allclose(weight,np.diff(original[0].geometry.volume_face),rtol=1.e-12,atol=1.e-12)
stages=sorted([load(f)for f in r.glob('check_*.json') if 69<float(f.stem[6:])<=grid[-1]],key=lambda v:v['t'])
assert len(stages) and stages[0]['t0']==69 and stages[-1]['t']==grid[-1]
assert all(z['passed'] and max(z['maxdiff'])<.01 for z in stages)
t=[];f=[];line=[]
for v in stages:
    z=r/("interval_%g.pkl"%v['t'])
    q=read(z)['half']
    assert len(q)==v['half']and q[-1][0].t==v['t']
    for y in q:
        t.append(float(y[0].t))
        f.append(np.stack(profiles(y[0])))
    line.append(dict(t=v['t'],trial=v['trial'],h=v['dt'],hash=sha(z)))
t=np.array(t);f=np.stack(f)
assert np.array_equal(t,grid[1::2]),('noncoincident times',t.size,len(grid))
truth=three[1::2]
diff=100*np.sqrt(np.sum((truth-f)**2*weight,axis=2)/np.sum(truth**2*weight,axis=2))
assert np.isfinite(diff).all()
print('ADDITIONAL_REFINEMENT',float(grid[-1]),n,len(t),diff.max(0).round(6),diff[-1].round(6),flush=True)
if n==512:
    out=D/'deliverables/diagnostics/local_grid_17'
    out.mkdir(exist_ok=True,parents=True)
    report=dict(power_MW=17,start_s=69.,end_s=71.,method='Continue from identical fine solution and BDF history. Compare the refined fine path with half its time step on this interval. No interpolation.',
           initial_history=sha(r/'interval_69.pkl'),original_max_pct=old['max_pct'],original_evidence=sha(a/'cloud_evidence_4/results/sensitivity_third1701/third_grid.json'),
           further_max_pct=diff.max(0).tolist(),further_peak_s=[float(t[i]) for i in diff.argmax(0)],final_pct=diff[-1].tolist(),
           new_h=1./64,fine_h=1./128,additional_h=1./256,verified_states=len(t),extra_steps=n,
           local_threshold_pct=1.,below_one_percent=bool(np.max(diff)<1.),
           intervals=line,proof=proof,checker=sha(Path(__file__)))
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    np.savetxt(out/'matched.csv',np.column_stack([t,diff]),delimiter=',',header='t_s,Ti_pct,Te_pct,ne_pct',comments='',fmt='%.12g')
    (out/'SHA256SUMS').write_text(''.join(sha(x)+'  '+x.name+'\n'for x in sorted(out.iterdir())if x.name!='SHA256SUMS'))
assert np.max(diff)<1,('local accuracy threshold exceeded',np.max(diff))
print('EXTRA_GRID_PASS',n,flush=True)
