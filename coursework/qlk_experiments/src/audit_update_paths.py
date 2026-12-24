"""Post-training, validation-only diagnostic. Calculate displacements of the parameters of the locked checkpoints. No access to the held-out data."""
import json,os,sys,hashlib,pickle
from pathlib import Path
import numpy as np
X=Path(__file__).resolve().parents[1];K=X/'checks'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def obj(p):return json.loads(p.read_text())
lock=K/'locked_models.json'
assert sha(lock)=='9074721757a3b6bd5e355074b5515417b1d525b74f8e0a99c30bd1b4e09bf0ca' and not sys.flags.optimize
locked=obj(lock);paths=locked['paths'];seed=obj(K/'initialization.json')
def weights(v):
 f=X/v['file']
 assert sha(f)==v['digest'] and not f.is_symlink()
 with f.open('rb')as handle:root=pickle.load(handle)
 if 'params'in root and len(root)==1:root=root['params']
 assert len(root)==8,list(root)[:2]
 a={k:np.concatenate([np.asarray(root[k]['params']['Dense_'+str(l)][j]).astype(np.float64).ravel()for l in range(4)for j in ('kernel','bias')])for k in sorted(root)}
 a['all']=np.concatenate(list(a.values()))
 assert a['all'].shape==(275464,)and np.all(np.isfinite(a['all']))
 return a
n=np.linalg.norm
initial={s:weights(v)for s,v in seed['weights'].items()}
a=initial['official']['all'];b=initial['point']['all']
baseline=dict(distance=float(n(b-a)),relative=float(n(b-a)/n(a)))
print('POINT_DISPLACEMENT',baseline,flush=True)
records={};history_summary={};evidence={}
for name in ('point','official','random'):
 result=X/f'runs/{name}/result.json'
 assert sha(result)==locked['results'][name]
 csv=X/f'runs/{name}/history.json'
 assert sha(csv)==obj(result)['history']
 history=obj(csv)
 assert len(history)==120
 evidence[name]=dict(result=sha(result),history=sha(csv))
 for mode in ('single','multi'):
    key=name+'_'+mode
    rows=[x[mode]for x in history]
    assert all(x['success']and len(x['accepted'])==2 for x in rows)
    d=dict(over_clip=sum(x['grad']>1 for x in rows),max_internal=max(max(x['accepted'])for x in rows),
        medians={k:float(np.median([x[k]for x in rows]))for k in ('grad','loss','aux')})
    for p in ('trajectory_grads','total_grads'):
        d[p]={}
        for net in ('itg','etg','tem','gamma'):
            v=np.array([n([g for k,g in x[p].items()if net in k])for x in rows])
            d[p][net]=dict(positive_norm=int(np.sum(v>0)),median=float(np.median(v)),maximum=float(v.max()))
    history_summary[key]=d
    print('UPDATE_PROFILE',key,d['over_clip'],[z['positive_norm']for z in d['trajectory_grads'].values()],[z['positive_norm']for z in d['total_grads'].values()],flush=True)
    assert paths[key]['update']==120
 allweights={md:weights(paths[name+'_'+md]['snapshot'])for md in ('single','multi')}
 records[name]={}
 for k,w in initial[name].items():
    u=allweights['single'][k]-w;v=allweights['multi'][k]-w
    assert min(n(u),n(v),n(w))>0
    row=dict(initial_norm=float(n(w)),single_relative=float(n(u)/n(w)),multi_relative=float(n(v)/n(w)),
        single_norm=float(n(u)),multi_norm=float(n(v)),between_norm=float(n(v-u)),between_relative=float(n(v-u)/n(w)),
        cosine=float(np.dot(u,v)/(n(u)*n(v))))
    assert -1.0000001<=row['cosine']<=1.0000001
    records[name][k]=row
 z=records[name]['all']
 print('PATH_DIRECTION',name,*[round(z[k],9)for k in ['single_relative','multi_relative','between_relative','cosine','single_norm','multi_norm']],flush=True)
payload=dict(locked=sha(lock),offline=baseline,updates=history_summary,paths=records,evidence=evidence,driver=sha(Path(__file__)),
    scope='Descriptive post hoc summary. Cosine describes two full displacements from the SAME initial weights including zero-valued biases. Does not measure local gradient agreement or establish causality.')
f=K/'parameter_diagnostics.json'
raw=json.dumps(payload,sort_keys=True,indent=2,allow_nan=False)+'\n'
if not f.exists():
 with f.open('x')as handle:handle.write(raw)
assert f.read_text()==raw
print('MOVEMENTS_CHECKED',sha(f))
