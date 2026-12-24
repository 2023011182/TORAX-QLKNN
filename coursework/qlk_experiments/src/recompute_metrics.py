"""Independent NumPy recomputation of reported metrics, schedules and provenance. No simulator or optimizer call."""
from pathlib import Path
import json,csv,sys,hashlib
import numpy as np
from collections import defaultdict,Counter
X=Path(__file__).resolve().parents[1];M=X/'metrics';C=X/'checks';R=X.parent/'qlk_reference/deliverables'
assert not sys.flags.optimize
def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1.e-10,atol=1.e-13)
def out(*v):print('CROSSCHECK',*v,flush=True)
protocol=load(X/'configs/comparison_protocol.json')
lock=load(C/'locked_models.json');m=load(M/'trajectory_metrics.json');pv=load(M/'point_metrics.json')
assert sha(C/'locked_models.json')==load(M/'selection_seal.json')['locked']and m['hash']==sha(M/'selection_seal.json')==pv['source_weights']
assert sha(C/'paired_schedule.npz')==lock['schedule']
paths=protocol['paths']
assert len(paths)==8 and set(paths)==set(lock['paths'])
with np.load(C/'paired_schedule.npz')as z:
 indices=z['windows'];aux=z['point']
random=np.random.default_rng(20261210)
ix=np.concatenate([random.permutation(117)for _ in range(2)])[:120]
assert np.array_equal(ix,indices)
assert np.array_equal(aux,random.integers(0,6653,size=(120,256)))
wins=[r for r in load(C/'training_windows.json')['windows']if r['group']=='train']
assert len(wins)==117
train=[]
with np.load(R/'18MW/reference_2s.npz')as a:
 rho=a['rho'];msk=(rho>=.25)&(rho<.9)
assert sum(msk)==16
for p in (18,20,22):
 with np.load(R/f'{p}MW/reference_2s.npz')as z:
    train.append(np.stack([z[k][:,msk] for k in ('T_i_keV','T_e_keV','n_e_m3')],-1))
sc=np.stack(train).std(axis=(0,1,2))
eq(sc,load(C/'training_windows.json')['scales'])
pairs={}
for src in ('point','official','random'):
 d=X/'runs'/src
 result=load(d/'result.json')
 assert sha(d/'result.json')==lock['results'][src]and sha(d/'history.json')==result['history']
 assert result['key']['initial']==load(C/'initialization.json')['weights'][src]['parameters']
 history=load(d/'history.json')
 assert len(history)==120 and [u['index']for u in history]==list(indices)
 for l,r in enumerate(history):
    win=wins[int(indices[l])]
    assert (r['update'],r['power'],r['start_s'])==(l+1,win['power'],win['t0'])
    for md in ('single','multi'):
        a=r[md]
        assert a['success'] and len(a['dt'])==2
        assert np.isfinite([a[k] for k in ('grad','loss','flux','gamma','aux')]).all()
        eq(a['aux'],.0875*a['flux']+.0125*a['gamma'])
        for n,t in zip(a['accepted'],a['dt']):
            assert len(t)==n and min(t)>0
            eq(2,sum(t))
 for mode in ('single','multi'):
    key=src+'_'+mode
    data=lock['paths'][key]
    checks=[load(d/f'val_{mode}_{t:03d}.json')for t in range(0,121,20)]
    valid=[(a['score'],a['update'])for a in checks if a['complete']and a['score']is not None]
    assert ((data['score'],data['update'])==min(valid)) if valid else (not data['complete_validation_found']and data['update']==120)
    assert data['snapshot']==checks[data['update']//20]['snapshot']
    assert sha(X/data['snapshot']['file'])==data['snapshot']['digest']
    assert data['final_layers_changed']==64
    pairs[key]=dict(chosen=data['update'],converged_validations=len(valid),
       gradient_nonzero={n:sum(v[mode]['trajectory_grads'][n]>0 for v in history) for n in history[0][mode]['trajectory_grads']},
       fully_unsplit=sum(v[mode]['accepted']==[1,1] for v in history))
 eq([v['single']['aux']for v in history[:1]],[v['multi']['aux']for v in history[:1]])
 out('pair',src,len(history),pairs[src+'_single']['chosen'],pairs[src+'_multi']['chosen'])
assert len(m['results'])==24
tests=protocol['test'];by={(a['path'],a['MW']):a for a in m['results']}
assert set(by)=={(k,mw)for k in paths for mw in tests}
tags=['rmse_Ti_keV','rmse_Te_keV','rmse_ne19']
traces=0
for (key,mw),r in by.items():
 q=load(M/f'free_{key}_{mw}.json')
 file=M/f'profiles_{key}_{mw}.npz'
 assert q['profiles']==sha(file)
 with np.load(file)as zx,np.load(R/f'{mw}MW/reference_2s.npz')as a:
    raw=np.stack([a[k]for k in ('T_i_keV','T_e_keV','n_e_m3')],-1)
    assert np.array_equal(zx['reference'],raw)
    yy=zx['prediction'];assert np.array_equal(yy[0],raw[0])
    assert len(yy)==1+r['valid_until_s']//2
    if r['completed']:
        assert len(yy)==41 and len(q['runs'])==3 and all(z['complete']and len(z['steps'])==40 for z in q['runs'])
        for z in q['runs']:
            assert all(i['code']==0 and i['flag']and i['finite']for i in z['steps'])
        eq(float(np.median([v['seconds'] for v in q['runs']])),r['runtime_median_seconds'])
        err=yy[1:,msk,:]-raw[1:,msk,:]
        vol=a['volume_m3'][1:,msk]
        sq=np.sum(err**2*vol[:,:,None],axis=1)/vol.sum(axis=1,keepdims=True)
        eq(np.sqrt(sq.mean(axis=0))/[1,1,1e19],[r[k]for k in tags])
        eq(float(np.mean(sq/sc**2)),r['solver_score'])
        bias=np.mean(np.sum(err*vol[:,:,None],axis=1)/vol.sum(axis=1,keepdims=True),axis=0)
        eq(bias/[1,1,1e19],[r[k.replace('rmse_','bias_')]for k in tags])
        traces+=1
    else:
        assert q['runs'][0]['reason']is not None and not any(k in r for k in tags)
for c in m['contrasts']:
 a,b=c['first'],c['second'];f=c['field']
 use=[p for p in tests if by[a,p]['completed']and by[b,p]['completed'] and c['power']in [p,'paired_mean']]
 assert c['n']==len(use)
 baseline,new=[sum(by[k,p][f]for p in use)/len(use)for k in (a,b)]
 eq(baseline,c['base']);eq(new,c['new']);eq(baseline-new,c['reduction'])
 if baseline>0:eq(c['reduction_pct'],100*(1.-new/baseline))
for r in m['aggregate']:
 k=r['path'];pp=r['common_powers']
 assert r['success']==sum(by[k,p]['completed']for p in tests)
 for name in ['solver_score']+tags:
    if pp:eq(r[name],sum(by[k,p][name]for p in pp)/len(pp))
    else:assert r[name]is None
out('simulations',traces,'completed',24-traces,'incomplete')
point=X.parent/'data/point_test.npz'
assert pv['source']==sha(point)and pv['predictions']==sha(M/'point_outputs.npz')
with np.load(point)as ref,np.load(M/'point_outputs.npz')as pr:
 assert np.array_equal(ref['row_id'],pr['row_id'])and len(ref['row_id'])==4000
 for k in paths:
    mean=[]
    for j,col in enumerate(ref['output_names'].tolist()):
        rec=next(v for v in pv['channels'] if v['path']==k and v['channel']==col and v['subset']=='all')
        ok=ref['mask'][:,j]&np.isfinite(ref['Y'][:,j])&np.all(np.isfinite([pr[n][:,j]for n in paths]),axis=0)
        assert np.array_equal(ok,pr['common'][:,j]) and rec['n']==sum(ok)
        e=pr[k][ok,j]-ref['Y'][ok,j]
        eq(sum(abs(e))/len(e),rec['mae'])
        mean.append(float(np.linalg.norm(e)/np.sqrt(len(e))/ref['scales'][j]))
        eq(mean[-1],rec['nRMSE'])
        if j in (0,3,6):
            stable=ok&(ref['Y'][:,j]<=1.e-4)
            assert rec['stable']==sum(stable)
            assert rec['false_positives']==sum(np.logical_and(stable,pr[k][:,j]>1.e-4))
    summary=next(v for v in pv['summary']if v['path']==k)
    eq(np.mean(mean[:7]),summary['mean_7_nRMSE']);eq(mean[-1],summary['gamma_nRMSE'])
out('point',len(paths),4000)
result=dict(models=len(paths),matched_windows=len(indices),distinct_windows=len(set(indices)),runs=24,complete=traces,point=4000,
    paired=pairs,locked=sha(C/'locked_models.json'),point_data=sha(M/'point_metrics.json'),trajectory=sha(M/'trajectory_metrics.json'),audit=sha(Path(__file__)))
(C/'recomputed_metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
out('PASS',sha(C/'recomputed_metrics.json'))
