"""Check local time resolution of the 22 MW episode against h/4 and h/8 trajectories."""
from export_checked import D,sha
from pathlib import Path
import sys,subprocess,json,csv
import numpy as np
assert not sys.flags.optimize
read=lambda f:json.loads(f.read_text())
def verified(folder):subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=folder,check=True)
e=D/'results/independent_replay'
b=e/'convergence22'
x=e/'refined22_a'
a=e/'peak_grid_proofs'
for folder in (b,x,a,D/'deliverables/22MW'):verified(folder)
pin='049fd611bc00b0bbbfa02ddd22531d5382b3c5f6ba4d289c49b4be98fff0227f'
assert sha(b/'SHA256SUMS')==pin and sha(x/'src/refine_22_local.py')=='de0df8ef8b2fc7cd69a37c1683a8bd68185e3e84ff8b8e73cdc555325fa25afc'
assert all(sha(g)==sha(D/'results/full22'/g.name)for g in b.glob('interval_*.pkl'))
with np.load(D/'deliverables/22MW/fine_all_steps.npz',allow_pickle=False) as z:
    mask=(z['t_s']>18)&(z['t_s']<=20)
    th=z['t_s'][mask]
    ref=np.stack([z[k][mask]for k in ('T_i_keV','T_e_keV','n_e_m3')],axis=1)
    v=z['volume_m3'][mask]
    assert ref.shape==(78,3,25) and th[-1]==20 and np.all(v>0)
    assert np.allclose(v,v[0],rtol=1.e-12,atol=0)
def finer(sec):return np.column_stack(((np.r_[18.,sec[:-1]]+sec)/2,sec)).flatten()
def diff(x,y):
    vv=v[0]
    return 100*np.sqrt(np.sum((x-y)**2*vv,axis=2)/np.sum(y**2*vv,axis=2))
def branch(k,steps):
    p=x/f'results/sensitivity_22_h{k}'
    m=read(p/'third_grid.json')
    assert (m['power'],m['start'],m['end'],m['subdivision'])==(22,18,20,k//2)
    assert m['manifest']==pin and m['initial_state_sha']==sha(b/'interval_18.pkl')
    assert m['method_sha256']==sha(x/'src/refine_22_local.py') and m['data']==sha(p/'refined_states.npz')
    with np.load(p/'refined_states.npz',allow_pickle=False) as z:
        t=z['time'];y=z['profiles']
    assert np.array_equal(t,steps) and y.shape==(len(steps),3,25)
    assert y.min()>0 and np.isfinite(y).all()and np.all(np.diff(t)>0)
    assert np.array_equal(t,[row['t']for row in m['steps']])
    r=np.array([row['res']for row in m['steps']])
    assert np.all(np.isfinite(r)) and max(abs(r))<=1.e-8
    np.testing.assert_allclose(diff(ref,y[k//2-1::k//2]),[w['compared_pct']for w in m['steps']if 'compared_pct'in w],rtol=1e-9,atol=1e-10)
    return y,float(max(abs(r)))
t4=finer(th);t8=finer(t4)
p,r4=branch(4,t4);q,r8=branch(8,t8)
with np.load(a/'results/sensitivity_peak_A_22/refined_states.npz',allow_pickle=False)as z:
    repeated=bool(np.array_equal(p[:60],z['profiles']) and np.array_equal(t4[:60],z['time']))
results=[];rows=[]
for label,t,m in [('h2_h4',th,diff(ref,p[1::2])),('h2_h8',th,diff(ref,q[3::4])),('h4_h8',t4,diff(p,q[1::2]))]:
    assert np.isfinite(m).all()
    results.append(dict(pair=label,compared=len(m),peak_pct=m.max(axis=0).tolist(),worst_s=t[np.argmax(m,axis=0)].tolist(),n_over_limit=int((m.max(axis=1)>=1).sum()),at_20s_pct=m[-1].tolist()))
    rows.extend([[label,ts,*values]for ts,values in zip(t,m)])
    print('BIS18_20',label,len(m),np.round(m.max(axis=0),5),'at20',np.round(m[-1],5),flush=True)
dest=D/'deliverables/diagnostics/local_grid_22'
dest.mkdir(exist_ok=True,parents=True)
with (dest/'matched.csv').open('w',newline='')as f:
    wr=csv.writer(f)
    wr.writerow(['pair','time_s','Ti_pct','Te_pct','ne_pct'])
    wr.writerows(rows)
report=dict(method='Conditional reruns from the original fine state and history at 18 s. Halve or quarter every fine step through 20 s. Compare at identical times only, using volume-weighted relative RMS and the finer reference in each pair. No states have been substituted into the original trajectory.',
             MW=22,segment=[18,20],repeat_first60=repeated,max_residual=max(r4,r8),results=results,
             runner=sha(x/'src/refine_22_local.py'),verification=sha(Path(__file__)),proof=sha(x/'SHA256SUMS'))
(dest/'summary.json').write_text(json.dumps(report,allow_nan=False,indent=2)+'\n')
(dest/'SHA256SUMS').write_text(''.join(sha(g)+'  '+g.name+'\n' for g in sorted(dest.iterdir())if g.is_file() and g.name!='SHA256SUMS'))
print('LOCAL22_CHECKS_DONE',repeated,max(r4,r8),flush=True)
