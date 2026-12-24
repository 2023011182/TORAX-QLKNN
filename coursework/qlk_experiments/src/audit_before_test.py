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
lock=load(C/'locked_models.json')
assert sha(C/'locked_models.json')=='9074721757a3b6bd5e355074b5515417b1d525b74f8e0a99c30bd1b4e09bf0ca'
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
for source in ('point','official','random'):
 d=X/'runs'/source
 history=load(d/'history.json')
 for md in ('single','multi'):
    row=pairs[source+'_'+md]
    tests=[load(d/f'val_{md}_{t:03d}.json')for t in range(0,121,20)]
    row['time']=[z['valid_until_s']for z in tests]
    row['score']=[z['score']for z in tests]
    row['pair_unsplit_both']=sum(a['single']['accepted']==[1,1]and a['multi']['accepted']==[1,1]for a in history)
    out(source,md,row['time'],row['fully_unsplit'],row['pair_unsplit_both'])
write_result=dict(runs=pairs,audit=sha(Path(__file__)),manifest=sha(C/'locked_models.json'),resource=load(X/'logs/training_1_resources.json')['elapsed_s'])
(C/'training_recomputed.json').write_text(json.dumps(write_result,allow_nan=False,indent=2)+'\n')
out('PASS',sha(C/'training_recomputed.json'))
