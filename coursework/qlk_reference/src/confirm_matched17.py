"""Check independent 17 MW three-grid data on both uniform and actual time grids."""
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
blocks=sorted([load(f)for f in case.glob('check_*.json')if 69<float(f.stem[6:])<=71],key=lambda v:v['t'])
assert blocks[0]['t0']==69 and blocks[-1]['t']==71 and all(v['passed']for v in blocks)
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
assert np.all(np.diff(tr)>0) and tr[-1]==71 and np.array_equal(tr[:224],t[1:448:2])
def pct(x,y):
    w=100*np.sqrt(np.sum((x-y)**2*vol,axis=2)/np.sum(y**2*vol,axis=2))
    assert np.isfinite(w).all()
    return w
both,ir,iu=np.intersect1d(tr,t,assume_unique=True,return_indices=True)
assert both[-1]==71 and len(both)>224
fixed=pct(pr[ir],uniform[iu])
print('UNIFORM_GRID_MATCH',len(both),np.round(fixed.max(axis=0),6),np.round(fixed[-1],6),flush=True)
if not release:sys.exit(0)
u=e/'tail_grid_17'
verify(u)
pre=u/'results/sensitivity_fine1701'
tail=u/'results/sensitivity_tail1701'
align=e/'finalquarter17'
verify(align)
assert sha(align/'SHA256SUMS')=='5e30685f5d3d7c0f8fc63269269cfaf5d5acf20b16a572a6df8c68ea4c3cd32e'
assert all(sha(x)==sha(case/x.name)for x in align.glob('interval_*.pkl'))
doc=load(tail/'third_grid.json')
assert doc['manifest']==sha(align/'SHA256SUMS') and doc['power']==17 and doc['start']==70.75 and doc['end']==71.
assert sha(u/'src/continue_quarter17.py')==doc['method_sha256']=='58fd6ea9c18163878b0a3ea2847f60893e0d452ccaff54023f555d21cf12b49f'
assert doc['data']==sha(tail/'refined_states.npz')and doc['initial_state_sha']==sha(pre/'backup_448.pkl')
assert doc['prior_profiles_sha']==sha(pre/'profiles_448.npz')
with np.load(pre/'profiles_448.npz',allow_pickle=False)as z:assert np.array_equal(z['profiles'],uniform[:448])
assert np.array_equal(np.array(pilot.profiles(read(pre/'backup_448.pkl')[0])),uniform[447])
with np.load(tail/'refined_states.npz',allow_pickle=False)as z:
    b=np.concatenate((uniform[:448],z['profiles']))
    tb=np.r_[t[:448],z['time']]
assert np.array_equal(tb[1::2],tr) and np.array_equal(tb[::2],(np.r_[69.,tr[:-1]]+tr)/2)
assert b.shape==(2*len(tr),3,25) and np.isfinite(b).all()and np.min(b)>0.
resid=float(max(resid,max(abs(w['res']) for w in doc['steps'])))
assert resid<=1.e-8 and np.isfinite(resid)
val=pct(pr,b[1::2])
np.testing.assert_allclose(val[224:],[v['compared_pct']for v in doc['steps'][1::2]],rtol=1e-9,atol=1e-10)
dest=D/'deliverables/diagnostics/local_grid_17'
dest.mkdir(parents=True,exist_ok=True)
for name,times,rows in [('matched',tr,val),('uniform_exact_matches',both,fixed)]:
    with (dest/(name+'.csv')).open('w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(['t_s','Ti_pct','Te_pct','ne_pct'])
        wr.writerows(zip(times,*rows.T))
largest=float(max(val.max(),fixed.max()))
summary=dict(MW=17,start_s=69,end_s=71,matched_times=len(val),extra_steps=len(tb),max_pct=val.max(axis=0).tolist(),final_pct=val[-1].tolist(),
    uniform_matched=len(fixed),uniform_max_pct=fixed.max(axis=0).tolist(),uniform_final_pct=fixed[-1].tolist(),max_res=resid,passed=largest<1.,
    scope='Start with accepted fine state and BDF history at 69 s. Bisect all fine steps on [69,71]. The continuation after 70.75 uses the independent extra-fine history. The separate fixed 1/256 s path is compared only at exactly coincident timestamps. No time interpolation.',
    source=sha(Path(__file__)),evidence=[sha(z/'SHA256SUMS')for z in (d,u,align)])
(dest/'summary.json').write_text(json.dumps(summary,allow_nan=False,indent=2)+'\n')
(dest/'SHA256SUMS').write_text(''.join(sha(f)+'  '+f.name+'\n' for f in sorted(dest.iterdir())if f.is_file()and f.name!='SHA256SUMS'))
print('THREE_GRIDS',len(val),np.round(val.max(axis=0),6),np.round(val[-1],6),largest<1.,flush=True)
assert largest<1.
