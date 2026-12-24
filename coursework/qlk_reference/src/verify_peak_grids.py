"""Recompute conditional third-grid comparisons from fine and extra-fine state arrays."""
from pathlib import Path
from export_checked import D,sha
import os,csv,sys,json,subprocess
import numpy as np
assert sys.argv[1:] in (['--available'],['--export']) and not sys.flags.optimize
release='--export' in sys.argv
ev=D/'results/independent_replay'
audit=ev/'peak_grid_proofs'
subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=audit,check=True)
assert sha(audit/'src/peak_resolution.py')=='3e4d11815903268ef7d0d6eb15f5bac05743d8e8ec5d727938925818947c0233'
assert sha(audit/'src/run_peak_grids.py')=='684a03418f596bb540193d050f3f2ae933135d101dfade0ded2e2693f1e8fd86'
pins=["07a5b3a35c378e8a353759802fd4b74f4a764266240279a577881d8d8da5daa3","06e033e062ee29e784b4c571bf8fdce1dc47bb37b2bc9e3fe9d3d43286379bca","ef491acdb243054d7f710df8d57eb700b61a69994f26589852dbd209d7ecc873","b5eae215348268f3dc2e7f0a73e0307feb5db1c646f32279940ee2ba777c5b74","c9db43c04cf986219e1b768d7b13420f57936a83368366851fd1d35603c59831","ddb977150ff92dad13ad387146db5455eedeb555c3b8cdf9c87c54acdb96ad62","7ec19c23e9a977cfb6e92abd34135fdd5fb1c3b9338fe11200fcce8c5ca17ecf"]
def load(f):return json.loads(f.read_text())
fields=['T_i_keV','T_e_keV','n_e_m3']
records=[]
details=[]
for p,pin in enumerate(pins,17):
    ref=D/f'deliverables/{p}MW'
    if not (ref/'fine_all_steps.npz').is_file():
        assert not release
        continue
    folder=(ev if p!=23 else audit/'results/independent_replay')/f'peak{p}'
    assert sha(folder/'SHA256SUMS')==pin
    hashes={s[1]:s[0]for s in [l.strip().split()for l in (folder/'SHA256SUMS').read_text().splitlines()]}
    assert hashes['selection.json']==sha(folder/'selection.json')
    select=load(folder/'selection.json')
    sk=select['selected']
    raw=D/f'results/full{p}'
    lo=sk['t0']; hi=sk['t']
    for t in lo,hi:
        name=f'interval_{t:g}.pkl'
        assert sha(raw/name)==hashes[name]
    assert sk==load(raw/f'check_{hi:g}.json') and sk['passed']
    dest=audit/f'results/sensitivity_peak_A_{p}'
    doc=load(dest/'third_grid.json')
    assert (doc['power'],doc['start'],doc['end'])==(p,lo,hi)
    assert doc['initial_state_sha']==hashes[f'interval_{lo:g}.pkl'] and doc['manifest']==pin
    assert doc['method_sha256']==sha(audit/'src/peak_resolution.py')
    assert doc['data']==sha(dest/'refined_states.npz')
    with np.load(dest/'refined_states.npz',allow_pickle=False)as s:
        sub=s['profiles']; times=s['time']
    assert sub.shape==(sk['half']*2,3,25) and np.all(np.isfinite(sub)) and sub.min()>0
    st=doc['steps']
    assert len(st)==len(times) and np.array_equal(times,[z['t'] for z in st])
    assert np.all(np.diff(times)>0) and times.min()>lo and times.max()==hi
    resid=max(abs(z['res'])for z in st)
    assert all(np.isfinite(z['res'])and abs(z['res'])<=1e-8 for z in st)
    with np.load(ref/'fine_all_steps.npz',allow_pickle=False)as f:
        a=f['t_s']
        ix=(a>lo)&(a<=hi)
        t=a[ix]
        assert np.array_equal(times[1::2],t) and np.array_equal(times[::2],(np.r_[lo,t[:-1]]+t)/2.)
        orig=np.stack([f[k][ix] for k in fields],axis=1)
        volume=f['volume_m3'][ix,None,:]
    b=sub[1::2]
    assert volume.shape==(len(b),1,25) and volume.min()>0
    val=100*np.sqrt(np.sum((orig-b)**2*volume,axis=2)/np.sum(b**2*volume,axis=2))
    np.testing.assert_allclose(val,[r['compared_pct']for r in st[1::2]],rtol=1.e-8,atol=1.e-10)
    peaks=val.max(axis=0)
    np.testing.assert_allclose(peaks,doc['max_pct'],rtol=1.e-8,atol=1.e-10)
    keynames=['Ti_pct','Te_pct','ne_pct']
    for i,ts in enumerate(t):
        details.append(dict(MW=p,t_s=float(ts),**dict(zip(keynames,val[i]))))
    blocks=load(ref/'accepted_timesteps.json')
    maxlog=max(max(z['maxdiff'])for z in blocks)
    records.append(dict(MW=p,start_s=lo,end_s=hi,selected_at_s=select['as_of'],n_steps=len(times),
    saved_h_to_half_max_pct=100*max(sk['maxdiff']),final_trajectory_worst_h_to_half_pct=100*maxlog,
    **dict(zip(keynames,peaks)),residual=resid,below_one_pct=bool(peaks.max()<1)))
    print('INTERVAL_CHECK',p,lo,hi,len(t),np.round(peaks,6),float(resid),flush=True)
if release:
    assert len(records)==7
    dest=D/'deliverables/diagnostics/extra_time_grid'
    dest.mkdir(parents=True,exist_ok=True)
    for name,rows in [('checks.csv',records),('matched.csv',details)]:
        with (dest/name).open('w',newline='')as f:
            out=csv.DictWriter(f,fieldnames=list(rows[0]))
            out.writeheader()
            out.writerows(rows)
    meta=dict(scope='One accepted interval selected per case by largest h vs h/2 time error up to selected_at_s. Start with the saved fine state and BDF history and halve the fine step again. This is a local check only.',
        source=sha(Path(__file__)),evidence=sha(audit/'SHA256SUMS'),cases=records)
    (dest/'summary.json').write_text(json.dumps(meta,allow_nan=False,indent=2)+'\n')
    (dest/'SHA256SUMS').write_text(''.join(sha(f)+'  '+f.name+'\n'for f in sorted(dest.iterdir())if f.is_file()and f.name!='SHA256SUMS'))
print('PEAK_AUDIT_DONE',len(records),len(details),[r['MW']for r in records if not r['below_one_pct']])
