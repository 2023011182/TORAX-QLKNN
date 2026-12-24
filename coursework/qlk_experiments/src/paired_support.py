"""Cloud-only matched-pair protocol, full-physics free predictions, numerical and source audit."""
import hashlib,os,sys,json,time,math,csv,platform,subprocess,resource
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
from release_protocol import X,R,confirm,sha,obj,save
import jax,jax.numpy as jp
import train_joint as j
import trainable_qlknn as q
assert not sys.flags.optimize and X==j.ROOT==q.ROOT
modes=('single','multi')
sources=('point','official','random')
fields=('Ti_keV','Te_keV','ne19')
units=np.array([1.,1.,1.e19])
seed=20261210
def say(tag,*a):print(tag,*a,flush=True)
def now():return datetime.now(timezone.utc).isoformat()
def info():
 a=confirm()
 gate=obj(X/'checks/training_gate.json')
 assert set(gate['cases'])=={'18','20','22','19'}and gate['source']==sha(X/'src/parallel_clearance.py')and gate['inputs']==sha(X/'checks/input_hashes.json')
 assert jax.config.x64_enabled
 say('BACKEND',jax.__version__,jax.devices(),jax.config.x64_enabled)
 return a
def write(t,data):
 tmp=t.with_suffix(t.suffix+'.pending')
 tmp.write_text(json.dumps(data,allow_nan=False,ensure_ascii=False,indent=2,sort_keys=True)+'\n')
 tmp.replace(t)
def append(p,z):
 with p.open('a')as fd:fd.write(json.dumps(z,allow_nan=False,ensure_ascii=False,sort_keys=True)+'\n')
def rows(p,values):
 assert len(values)
 keys=list(dict.fromkeys(k for r in values for k in r))
 with p.open('w',newline='',encoding='utf-8-sig')as fp:
    f=csv.DictWriter(fp,fieldnames=keys)
    f.writeheader();f.writerows(values)
def treehash(params):
 h=hashlib.sha256()
 for pp,v in jax.tree_util.tree_flatten_with_path(params)[0]:
    a=np.asarray(v)
    h.update(repr((jax.tree_util.keystr(pp),str(a.dtype),a.shape)).encode());h.update(a.tobytes())
 return h.hexdigest()
def verify_params(p):
 assert len(p)==8 and q.parameter_counts(p)['total']==275464
 assert set(q.NETWORK_NAMES)==set(p)
 for net,name in zip(p.values(),p.keys()):
    for i,(l,r)in enumerate([(9,128),(128,128),(128,128),(128,1)]):
        a=net['params'][f'Dense_{i}']
        assert a['kernel'].shape==(l,r)and a['bias'].shape==(r,)
 assert all(np.asarray(v).dtype==np.float64 and np.isfinite(v).all()for v in jax.tree.leaves(p))
 return treehash(p)
def load_params(f):
 return jax.tree.map(jp.asarray,q.load_params(f))
def store_params(f,p):
 s=verify_params(p)
 if not f.exists():
    tmp=f.with_name('.write_'+f.name);q.save_params(tmp,p);tmp.replace(f)
 assert verify_params(load_params(f))==s
 return dict(file=str(f.relative_to(X)),digest=sha(f),parameters=s)
def get_params(meta):
 f=X/meta['file'];assert sha(f)==meta['digest']
 p=load_params(f);assert verify_params(p)==meta['parameters']
 return p
def changes(before,after):
 z={}
 for name in before:
    layers={}
    for k in before[name]['params']:
        a,b=[v[name]['params'][k]for v in [before,after]]
        layers[k]={attr:float(np.linalg.norm(np.asarray(a[attr])-np.asarray(b[attr])))for attr in a}
    z[name]=layers
 return z
def changed(report):
 return sum(delta>0 for tree in report.values()for layer in tree.values()for delta in layer.values())
def source_weights():
 model,A=q.load_model(X/'weights/A')
 bdone=obj(X/'results/B_DONE.json')
 bpath=X/'weights/B.pkl'
 assert sha(bpath)==bdone['checkpoint_sha256'] and bdone['all_candidates_completed'] and not bdone['test_labels_used']
 B=load_params(bpath)
 assert changed(changes(A,B))==64
 rng=np.random.default_rng(seed)
 def rand(a):
    if a.ndim==1:return jp.zeros_like(a)
    assert a.ndim==2
    limit=np.sqrt(6./sum(a.shape))
    return jp.asarray(rng.uniform(-limit,limit,size=a.shape),dtype=a.dtype)
 init=dict(official=A,point=B,random=jax.tree.map(rand,A))
 meta={k:store_params(X/f'weights/initial_{k}.pkl',v)for k,v in init.items()}
 save(X/'checks/initialization.json',dict(weights=meta,point_all_layers=changes(A,B),rng='PCG64, JAX tree order, Glorot uniform, zeros for biases',seed=seed))
 return model,init
def pointdata(tag):
 assert tag in ('train','val')
 with np.load(X/f'data/point_{tag}.npz',allow_pickle=False)as a:
    return tuple(jp.asarray(a[k])for k in ('X','Y','mask','scales'))
def refs():
 r=[j.load_reference(X/f'references/ref_train_{k}.pkl')for k in (18,20,22)]
 val=j.load_reference(X/'references/ref_val_19.pkl')
 wins=sum([list(j.make_windows(u))for u in r],[])
 s,w=j.training_scales(r)
 cfg=obj(X/'checks/training_windows.json')
 assert np.allclose(s,cfg['scales'],rtol=1e-10)and np.allclose(w,cfg['weight'],rtol=1e-10)
 assert len(wins)==117 and len(val['states'])==41
 return wins,val,s,w
def schedule():
 rng=np.random.default_rng(seed)
 idx=np.concatenate([rng.permutation(117) for _ in range(2)])[:120]
 rows_aux=rng.integers(0,6653,size=(120,256))
 assert len(set(idx[:117]))==117
 p=X/'checks/paired_schedule.npz'
 if not p.exists():np.savez(p,windows=idx,point=rows_aux)
 with np.load(p,allow_pickle=False)as a:
    assert np.array_equal(a['windows'],idx)and np.array_equal(a['point'],rows_aux)
 return idx,rows_aux,sha(p)
def model_torax():
 q.install_torax_patch()
 step=j.build_step(X/'configs/baseline.json')
 base=step.runtime_params_provider
 return base,step
def make_forward(base,step):
 @jax.jit
 def advance(p,power,state,post,target):
    provider=j.power_provider(base,p,power)
    st,po,n,ok,dt=j.advance_to(step,provider,state,post,target,max_steps=16)
    code=st.solver_numeric_outputs.solver_error_state
    return (st,po),(n,ok,dt,code,st.t,j.get_profiles(st))
 return advance
def feedback(power,t0,dt,peak):
 remain=2.
 retries=0
 for i,h in enumerate(dt):
    if not (0<h<=remain+1.e-8):raise ArithmeticError(('invalid time step',power,t0,h,remain))
    n=int(round(math.log(remain/h,3)))
    if n<0 or not np.isclose(h,remain/3**n,rtol=1e-6,atol=1e-10):return None
    remain-=h;retries+=n
 assert abs(remain)<1.e-8
 return retries
def free(p,ref,advance,s,w):
 mw=int(ref['power_MW'])
 power=jp.asarray(float(mw),dtype=jp.float64)
 state=ref['states'][0];post=ref['posts'][0]
 assert float(state.t)==0.
 ref_y=np.stack([np.asarray(j.get_profiles(z))for z in ref['states']])
 assert ref_y.shape==(41,25,3)
 y=[ref_y[0]]
 records=[];failure=None;retries=0
 start=time.perf_counter()
 for target in range(2,81,2):
    (state,post),report=advance(p,power,state,post,jp.asarray(float(target),dtype=jp.float64))
    n,ok,dt,code,t,profiles=jax.device_get(report)
    n=int(n);hit=float(t)
    actual_dt=np.array(dt[:n],float)
    finite=np.isfinite(profiles).all() and np.isfinite(actual_dt).all() and np.isfinite(hit)
    valid=bool(ok)and int(code)==0 and 1<=n<=16 and finite and abs(hit-target)<1.e-8 and np.min(profiles)>0 and abs(actual_dt.sum()-2.)<1.e-8
    record=dict(target=target,t=hit if np.isfinite(hit)else None,accepted=n,flag=bool(ok),code=int(code),finite=bool(finite),
        dt=[float(z)if np.isfinite(z)else None for z in actual_dt])
    records.append(record)
    if not valid:
        failure=dict(record,reason='incomplete interval, failed strict solver check, nonphysical or nonfinite profile')
        break
    record['inferred_retries']=feedback(mw,target-2,actual_dt,16)
    if retries is not None:retries=None if record['inferred_retries']is None else retries+record['inferred_retries']
    y.append(profiles)
 jax.block_until_ready((state,post))
 sec=time.perf_counter()-start
 y=np.stack(y)
 ok=failure is None and len(y)==41
 score=None
 if ok:
    err=(y[1:]-ref_y[1:])/np.asarray(s)
    score=float(np.mean(np.einsum('trv,r->tv',err**2,np.asarray(w))))
    assert score>=0 and np.isfinite(score)
 return dict(power=mw,complete=ok,score=score,valid_until_s=2*(len(y)-1),n_steps=sum(x['accepted']for x in records),
    intervals_split=sum(x['accepted']>1 for x in records),retries=retries,reason=failure,steps=records,seconds=sec),y,ref_y
