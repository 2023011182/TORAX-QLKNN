"""Compare only the verified 2..72 s prefix on two distinct time grids AFTER the complete blind evaluation and metric audit. Both histories end at 72 s for this calculation. No surrogate, solver, full score or checkpoint is modified."""
from pathlib import Path
import sys,os,hashlib,json
import numpy as np
X=Path(__file__).resolve().parents[1]; C=X.parent
D=C/'qlk_reference'; B=C/'qlk_gridfinal17'; E=C/'qlk_gridcheck17/evidence'
assert D.resolve()==Path(os.environ['D']).resolve()and not sys.flags.optimize
def obj(f):return json.loads(f.read_text())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
K=X/'checks'
M=X/'metrics'
lock=K/'locked_models.json'
assert sha(lock)=='9074721757a3b6bd5e355074b5515417b1d525b74f8e0a99c30bd1b4e09bf0ca'
gate=K/'ready_for_training.json'
seal=M/'selection_seal.json'
assert obj(seal)['locked']==sha(lock)and obj(seal)['archived']==sha(gate)
audit=K/'recomputed_metrics.json'
assert audit.is_file()
primary=obj(M/'trajectory_metrics.json')
assert primary['hash']==sha(seal)and len(primary['results'])==24
manifest=D/'deliverables/17MW/SHA256SUMS'
assert obj(gate)['numerics']['17']['manifest']==sha(manifest)==obj(B/'evidence/17MW_delivery.json')['manifest']
assert sha(E/'immutable_prefix.json')=='0680b74d469c0cea40cdb6c655d173d7ceb7d7feb705e0d7845e923623358d2f'
assert sha(B/'evidence/immutable_prefix.json')=='8450caf55a3e1923a9f494ae9527a45abc62178bf958c78f3ccc490cce6fbbb5'
repeat=E/'exact_time_repetition/summary.json'
assert sha(repeat)=='ae15079567074d0a4df67f5d8bf2b44237d8ae4b9e791644520e9e079fd8bee6'
told=D/'results/full17'; tnew=B/'results/full17'
assert obj(repeat)['original']==sha(told/'check_72.json')and obj(repeat)['revised']==sha(tnew/'check_72.json')
assert sha(told/'cfg.json')==sha(tnew/'cfg.json')
sys.path.append(str(D/'src'))
from export_checked import read
import train_joint as j
a=obj(K/'training_windows.json')
s=np.asarray(a['scales']);w=np.asarray(a['weight'])
assert w.shape==(25,) and np.count_nonzero(w)==16 and np.isclose(w.sum(),1.)
times=np.arange(2,73,2)
def collect(home):
    states=[];provenance={}
    for t in times:
        c=home/f'check_{t}.json'
        q=obj(c)
        assert q['passed']and q['t']==t and q['checked_through_s']==t and max(q['maxdiff'])<.01 and q['maxres']<=1.e-8
        f=home/f'interval_{t}.pkl'
        if t<=66:assert sha(c)==sha(tnew/c.name)and sha(f)==sha(tnew/f.name)
        st,post,prev,lg=read(f)['half'][-1]
        assert float(st.t)==lg['t']==t and lg['branch']=='half'and lg['trial']==q['trial']
        states.append(np.asarray(j.get_profiles(st)))
        provenance[str(t)]=[sha(c),sha(f)]
    return np.stack(states),provenance
old,proof0=collect(told)
new,proof1=collect(tnew)
assert old.shape==new.shape==(36,25,3) and np.isfinite(old).all() and np.isfinite(new).all()
assert np.array_equal(old[:33],new[:33])
for t in [68,70,72]:
    i=int(t/2-1);assert not np.array_equal(old[i],new[i])
with np.load(D/'deliverables/17MW/reference_2s.npz')as z:
    assert np.array_equal(times,z['t_s'][1:37])
    assert np.array_equal(new,np.stack([z[k][1:37]for k in ['T_i_keV','T_e_keV','n_e_m3']],axis=2))
    rho=z['rho'];u=z['volume_m3'][1:37]*((rho>=.25)&(rho<.90))
    assert np.allclose(w[None,:],u/u.sum(1,keepdims=True),atol=1.e-13,rtol=1.e-13)
models=obj(lock)['paths']
scores={}
def compare(v,r):
    frame=(((v-r)/s)**2*w[None,:,None]).sum(1).mean(1)
    return dict(all36=float(frame.mean()),shared33=float(frame[:33].mean()),last3=float(frame[33:].mean()),final3=frame[33:].tolist())
for name in models:
    gf=M/f'free_{name}_17.json';f=M/f'profiles_{name}_17.npz'
    assert sha(f)==obj(gf)['profiles'] and obj(gf)['bound']==sha(seal)
    if not next(j for j in primary['results'] if j['path']==name and j['MW']==17)['completed']:continue
    with np.load(f,allow_pickle=False)as z:
        assert np.array_equal(z['reference'][1:37],new) and np.array_equal(z['t_s'][1:37],times)
        pred=z['prediction'][1:37]
        assert pred.shape==(36,25,3)
        v=dict(old=compare(pred,old),new=compare(pred,new),source=sha(f))
        assert v['old']['shared33']==v['new']['shared33']
        scores[name]=v
comparisons=[('official','point'),('point','point_multi'),('point','point_single')]+[(k+'_single',k+'_multi')for k in ['official','point','random']]
pairs=[]
for a0,b0 in comparisons:
    if a0 not in scores or b0 not in scores:continue
    c=dict(first=a0,second=b0)
    for horizon in ['all36','last3']:
        d={}
        for refname in ['old','new']:
            u,v=[scores[p][refname][horizon]for p in (a0,b0)]
            d[refname]=dict(delta=float(u-v),relative_pct=float((u-v)/u*100))
        c[horizon]=dict(**d,reversed=bool(np.sign(d['old']['delta'])!=np.sign(d['new']['delta'])))
    assert np.isclose(c['all36']['new']['delta']-c['all36']['old']['delta'],(c['last3']['new']['delta']-c['last3']['old']['delta'])/12,atol=1.e-12,rtol=1.e-9)
    print('PREFIX',a0,b0,[(h,round(c[h]['old']['relative_pct'],6),round(c[h]['new']['relative_pct'],6))for h in ['all36','last3']],flush=True)
    pairs.append(c)
data=dict(scope='Post hoc 17 MW only. Whole 36 exact frames 2-72 s and the 3 exact shared sampling times after the common 66 s checkpoint. Compare distinct accepted prefixes at matching times without splicing. Original path has no 80 s score. Only frozen models with complete official 80 s run at 17 MW evaluated. No update or new selection.',scores=scores,paired=pairs,proof_old=proof0,proof_new=proof1,
    prefix_differences=compare(old,new),record=sha(repeat),models=sha(lock),audit=sha(audit),code=sha(Path(__file__)),metrics=sha(M/'trajectory_metrics.json'))
f=M/'history_sensitivity_17.json'
raw=json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+'\n'
if not f.exists():
    with f.open('x')as g:g.write(raw)
assert f.read_text()==raw
print('PREFIX_VERIFIED',len(scores),len(pairs),sha(f))
